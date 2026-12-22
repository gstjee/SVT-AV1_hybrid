/*
 * Vulkan Compute Hybrid Offload — Core Runtime (Iris Xe / Unified Memory)
 */
#include "vk_hybrid_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

double vk_hybrid_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t find_memory_type(VkHybridContext* ctx, uint32_t type_bits, VkMemoryPropertyFlags required,
                                 VkMemoryPropertyFlags preferred) {
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount; i++) {
        if (!(type_bits & (1u << i))) {
            continue;
        }
        VkMemoryPropertyFlags flags = ctx->mem_props.memoryTypes[i].propertyFlags;
        if ((flags & preferred) == preferred) {
            return i;
        }
        if (fallback == UINT32_MAX && (flags & required) == required) {
            fallback = i;
        }
    }
    return fallback;
}

bool vk_hybrid_ensure_buffer(VkHybridContext* ctx, VkHybridBuffer* b, VkDeviceSize needed) {
    if (b->buf != VK_NULL_HANDLE && b->size >= needed) {
        return true;
    }
    vk_hybrid_destroy_buffer(ctx, b);
    if (needed == 0) {
        return true;
    }
    // Round up to 64 KiB granularity to avoid reallocating on minor resolution changes.
    VkDeviceSize alloc_sz = (needed + 65535u) & ~((VkDeviceSize)65535u);

    VkBufferCreateInfo bi = {0};
    bi.sType              = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size               = alloc_sz;
    bi.usage              = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bi, NULL, &b->buf) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, b->buf, &req);

    // Prefer unified memory: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (0x000f on Iris Xe)
    VkMemoryPropertyFlags req_flags  = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags pref_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | req_flags |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    uint32_t mem_idx = find_memory_type(ctx, req.memoryTypeBits, req_flags, pref_flags);
    if (mem_idx == UINT32_MAX) {
        vk_hybrid_destroy_buffer(ctx, b);
        return false;
    }

    VkMemoryAllocateInfo ai = {0};
    ai.sType                = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize       = req.size;
    ai.memoryTypeIndex      = mem_idx;
    if (vkAllocateMemory(ctx->device, &ai, NULL, &b->mem) != VK_SUCCESS) {
        vk_hybrid_destroy_buffer(ctx, b);
        return false;
    }
    if (vkBindBufferMemory(ctx->device, b->buf, b->mem, 0) != VK_SUCCESS) {
        vk_hybrid_destroy_buffer(ctx, b);
        return false;
    }
    if (vkMapMemory(ctx->device, b->mem, 0, alloc_sz, 0, &b->mapped) != VK_SUCCESS) {
        vk_hybrid_destroy_buffer(ctx, b);
        return false;
    }
    b->size = alloc_sz;
    return true;
}

void vk_hybrid_destroy_buffer(VkHybridContext* ctx, VkHybridBuffer* b) {
    if (b->mapped && b->mem != VK_NULL_HANDLE) {
        vkUnmapMemory(ctx->device, b->mem);
        b->mapped = NULL;
    }
    if (b->buf != VK_NULL_HANDLE) {
        vkDestroyBuffer(ctx->device, b->buf, NULL);
        b->buf = VK_NULL_HANDLE;
    }
    if (b->mem != VK_NULL_HANDLE) {
        vkFreeMemory(ctx->device, b->mem, NULL);
        b->mem = VK_NULL_HANDLE;
    }
    b->size = 0;
}

VkShaderModule vk_hybrid_create_shader_module(VkHybridContext* ctx, const uint32_t* code, size_t byte_size) {
    VkShaderModuleCreateInfo ci = {0};
    ci.sType                    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize                 = byte_size;
    ci.pCode                    = code;
    VkShaderModule mod          = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx->device, &ci, NULL, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

VkHybridContext* vk_hybrid_create(bool enable_stats) {
    VkHybridContext* ctx = (VkHybridContext*)calloc(1, sizeof(VkHybridContext));
    if (!ctx) {
        return NULL;
    }
    pthread_mutex_init(&ctx->lock, NULL);
    ctx->enable_stats = enable_stats;

    VkApplicationInfo app = {0};
    app.sType             = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName  = "SVT-AV1-VulkanHybrid";
    app.apiVersion        = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici = {0};
    ici.sType                = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo     = &app;
    if (vkCreateInstance(&ici, NULL, &ctx->instance) != VK_SUCCESS) {
        fprintf(stderr, "[vk_hybrid] vkCreateInstance failed, falling back to CPU.\n");
        vk_hybrid_destroy(ctx);
        return NULL;
    }

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &dev_count, NULL);
    if (dev_count == 0) {
        fprintf(stderr, "[vk_hybrid] No Vulkan devices found, falling back to CPU.\n");
        vk_hybrid_destroy(ctx);
        return NULL;
    }
    VkPhysicalDevice* devs = (VkPhysicalDevice*)calloc(dev_count, sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(ctx->instance, &dev_count, devs);

    // Prefer integrated GPU (e.g. Intel Iris Xe), then discrete, then any non-CPU.
    VkPhysicalDevice best_dev = VK_NULL_HANDLE;
    int              best_pri = -1;
    uint32_t         best_qf  = 0;

    for (uint32_t i = 0; i < dev_count; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devs[i], &props);
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qf_count, NULL);
        VkQueueFamilyProperties* qfs = (VkQueueFamilyProperties*)calloc(qf_count, sizeof(VkQueueFamilyProperties));
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qf_count, qfs);
        uint32_t compute_qf = UINT32_MAX;
        for (uint32_t q = 0; q < qf_count; q++) {
            if (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                compute_qf = q;
                break;
            }
        }
        free(qfs);
        if (compute_qf == UINT32_MAX) {
            continue;
        }
        int pri = 0;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            pri = 3;
        } else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            pri = 2;
        } else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) {
            pri = 1;
        }
        if (pri > best_pri) {
            best_pri = pri;
            best_dev = devs[i];
            best_qf  = compute_qf;
            snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", props.deviceName);
            ctx->timestamp_period_ns = (double)props.limits.timestampPeriod;
            ctx->has_timestamps      = (props.limits.timestampPeriod > 0.0f);
        }
    }
    free(devs);

    if (best_dev == VK_NULL_HANDLE || best_pri <= 0) {
        fprintf(stderr, "[vk_hybrid] No hardware Vulkan GPU with compute queue found, falling back to CPU.\n");
        vk_hybrid_destroy(ctx);
        return NULL;
    }

    ctx->phys_dev     = best_dev;
    ctx->queue_family = best_qf;
    vkGetPhysicalDeviceMemoryProperties(ctx->phys_dev, &ctx->mem_props);

    VkPhysicalDevice8BitStorageFeatures f8 = {0};
    f8.sType                               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    VkPhysicalDeviceFeatures2 f2           = {0};
    f2.sType                               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext                               = &f8;
    vkGetPhysicalDeviceFeatures2(ctx->phys_dev, &f2);
    ctx->has_int64     = f2.features.shaderInt64 == VK_TRUE;
    ctx->has_int8_ssbo = f8.storageBuffer8BitAccess == VK_TRUE;

    if (!ctx->has_int64 || !ctx->has_int8_ssbo) {
        fprintf(stderr, "[vk_hybrid] Device '%s' lacks shaderInt64/storageBuffer8BitAccess, falling back to CPU.\n",
                ctx->device_name);
        vk_hybrid_destroy(ctx);
        return NULL;
    }

    float                   qprio = 1.0f;
    VkDeviceQueueCreateInfo qci   = {0};
    qci.sType                     = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex          = ctx->queue_family;
    qci.queueCount                = 1;
    qci.pQueuePriorities          = &qprio;

    VkPhysicalDeviceShaderIntegerDotProductFeatures en_dp = {0};
    en_dp.sType                                           = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    en_dp.shaderIntegerDotProduct                         = VK_TRUE;

    VkPhysicalDevice8BitStorageFeatures en_f8 = {0};
    en_f8.sType                               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    en_f8.pNext                               = &en_dp;
    en_f8.storageBuffer8BitAccess             = VK_TRUE;
    VkPhysicalDeviceFeatures en_f             = {0};
    en_f.shaderInt64                          = VK_TRUE;

    VkDeviceCreateInfo dci   = {0};
    dci.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext                = &en_f8;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos    = &qci;
    dci.pEnabledFeatures     = &en_f;
    if (vkCreateDevice(ctx->phys_dev, &dci, NULL, &ctx->device) != VK_SUCCESS) {
        fprintf(stderr, "[vk_hybrid] vkCreateDevice failed, falling back to CPU.\n");
        vk_hybrid_destroy(ctx);
        return NULL;
    }

    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);

    VkCommandPoolCreateInfo pci = {0};
    pci.sType                   = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags                   = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex        = ctx->queue_family;
    if (vkCreateCommandPool(ctx->device, &pci, NULL, &ctx->cmd_pool) != VK_SUCCESS) {
        vk_hybrid_destroy(ctx);
        return NULL;
    }

    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType                       = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool                 = ctx->cmd_pool;
    cbai.level                       = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount          = 1;
    if (vkAllocateCommandBuffers(ctx->device, &cbai, &ctx->cmd_buf) != VK_SUCCESS) {
        vk_hybrid_destroy(ctx);
        return NULL;
    }

    VkFenceCreateInfo fci = {0};
    fci.sType             = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx->device, &fci, NULL, &ctx->fence) != VK_SUCCESS) {
        vk_hybrid_destroy(ctx);
        return NULL;
    }

    if (ctx->enable_stats && ctx->has_timestamps) {
        VkQueryPoolCreateInfo qpci = {0};
        qpci.sType                 = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType             = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount            = 3;
        if (vkCreateQueryPool(ctx->device, &qpci, NULL, &ctx->query_pool) != VK_SUCCESS) {
            ctx->query_pool = VK_NULL_HANDLE;
        }
    }

    fprintf(stderr, "[vk_hybrid] Initialized device: %s (int64=1, int8_ssbo=1, timestamps=%d)\n",
            ctx->device_name,
            ctx->query_pool != VK_NULL_HANDLE ? 1 : 0);
    return ctx;
}

void vk_hybrid_destroy(VkHybridContext* ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->enable_stats && ctx->stats.cdef_dispatches > 0) {
        double n = (double)ctx->stats.cdef_dispatches;
        fprintf(stderr,
                "[vk_hybrid stats] CDEF: %llu frames (avg %.1f active FBs) | "
                "upload=%.2fms (%.3fms/f) dir_gpu=%.2fms (%.3fms/f) mse_gpu=%.2fms (%.3fms/f) gpu=%.2fms (%.3fms/f) wait=%.2fms (%.3fms/f) readback=%.2fms (%.3fms/f)\n",
                (unsigned long long)ctx->stats.cdef_dispatches,
                (double)ctx->stats.cdef_active_fbs / n,
                ctx->stats.cdef_upload_ms,
                ctx->stats.cdef_upload_ms / n,
                ctx->stats.cdef_dir_gpu_ms,
                ctx->stats.cdef_dir_gpu_ms / n,
                ctx->stats.cdef_mse_gpu_ms,
                ctx->stats.cdef_mse_gpu_ms / n,
                ctx->stats.cdef_gpu_ms,
                ctx->stats.cdef_gpu_ms / n,
                ctx->stats.cdef_wait_ms,
                ctx->stats.cdef_wait_ms / n,
                ctx->stats.cdef_readback_ms,
                ctx->stats.cdef_readback_ms / n);
    }
    if (ctx->enable_stats && ctx->stats.mctf_dispatches > 0) {
        double n = (double)ctx->stats.mctf_dispatches;
        fprintf(stderr,
                "[vk_hybrid stats] MCTF: %llu frames (avg %.1f tasks, cache %llu hits / %llu misses) | "
                "upload=%.2fms (%.3fms/f) subpel_gpu=%.2fms (%.3fms/f) filt_gpu=%.2fms (%.3fms/f) gpu=%.2fms (%.3fms/f) wait=%.2fms (%.3fms/f) readback=%.2fms (%.3fms/f)\n",
                (unsigned long long)ctx->stats.mctf_dispatches,
                (double)ctx->stats.mctf_tasks / n,
                (unsigned long long)ctx->stats.mctf_cache_hits,
                (unsigned long long)ctx->stats.mctf_cache_misses,
                ctx->stats.mctf_upload_ms,
                ctx->stats.mctf_upload_ms / n,
                ctx->stats.mctf_subpel_gpu_ms,
                ctx->stats.mctf_subpel_gpu_ms / n,
                ctx->stats.mctf_filt_gpu_ms,
                ctx->stats.mctf_filt_gpu_ms / n,
                ctx->stats.mctf_gpu_ms,
                ctx->stats.mctf_gpu_ms / n,
                ctx->stats.mctf_wait_ms,
                ctx->stats.mctf_wait_ms / n,
                ctx->stats.mctf_readback_ms,
                ctx->stats.mctf_readback_ms / n);
    }

    if (ctx->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(ctx->device);
        vk_hybrid_mctf_destroy(ctx);
        vk_hybrid_cdef_destroy(ctx);
        if (ctx->query_pool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(ctx->device, ctx->query_pool, NULL);
        }
        if (ctx->fence != VK_NULL_HANDLE) {
            vkDestroyFence(ctx->device, ctx->fence, NULL);
        }
        if (ctx->cmd_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
        }
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(ctx->instance, NULL);
    }
    pthread_mutex_destroy(&ctx->lock);
    free(ctx);
}

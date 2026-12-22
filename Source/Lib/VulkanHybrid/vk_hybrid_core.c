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

bool vk_hybrid_import_host_buffer(VkHybridContext* ctx, const void* host_ptr, size_t size,
                                  VkBuffer* out_buf, VkDeviceMemory* out_mem, uint64_t* out_bda) {
    if (!ctx->has_ext_mem_host || !ctx->has_bda || !host_ptr || size == 0) {
        return false;
    }
    const uintptr_t align = (uintptr_t)ctx->ext_mem_host_align;
    if (align == 0 || ((uintptr_t)host_ptr & (align - 1)) != 0) {
        return false;
    }
    const VkDeviceSize sz = ((VkDeviceSize)size + (align - 1)) & ~(align - 1);

    VkMemoryHostPointerPropertiesEXT hp = {0};
    hp.sType                            = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    if (ctx->pfn_get_host_ptr_props(ctx->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                    (void*)host_ptr, &hp) != VK_SUCCESS) {
        return false;
    }

    VkExternalMemoryBufferCreateInfo embci = {0};
    embci.sType                            = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    embci.handleTypes                      = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferCreateInfo bi = {0};
    bi.sType              = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.pNext              = &embci;
    bi.size               = sz;
    bi.usage              = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bi.sharingMode        = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(ctx->device, &bi, NULL, &buf) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, buf, &req);
    uint32_t valid_bits = req.memoryTypeBits & hp.memoryTypeBits;
    uint32_t mem_idx    = find_memory_type(ctx, valid_bits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mem_idx == UINT32_MAX) {
        mem_idx = find_memory_type(ctx, valid_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    }
    if (mem_idx == UINT32_MAX) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        return false;
    }

    VkImportMemoryHostPointerInfoEXT ihp = {0};
    ihp.sType                            = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    ihp.handleType                       = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    ihp.pHostPointer                     = (void*)host_ptr;

    VkMemoryAllocateFlagsInfo afi = {0};
    afi.sType                     = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.pNext                     = &ihp;
    afi.flags                     = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo ai = {0};
    ai.sType                = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext                = &afi;
    ai.allocationSize       = (req.size > sz) ? req.size : sz;
    ai.memoryTypeIndex      = mem_idx;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(ctx->device, &ai, NULL, &mem) != VK_SUCCESS) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        return false;
    }
    if (vkBindBufferMemory(ctx->device, buf, mem, 0) != VK_SUCCESS) {
        vkFreeMemory(ctx->device, mem, NULL);
        vkDestroyBuffer(ctx->device, buf, NULL);
        return false;
    }

    VkBufferDeviceAddressInfo bdai = {0};
    bdai.sType                     = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer                    = buf;
    uint64_t addr                  = ctx->pfn_get_buf_addr(ctx->device, &bdai);
    if (addr == 0) {
        vkFreeMemory(ctx->device, mem, NULL);
        vkDestroyBuffer(ctx->device, buf, NULL);
        return false;
    }
    *out_buf = buf;
    *out_mem = mem;
    *out_bda = addr;
    return true;
}

static void destroy_import_slot(VkHybridContext* ctx, VkHybridImportedBuf* slot) {
    if (slot->buf != VK_NULL_HANDLE) {
        vkDestroyBuffer(ctx->device, slot->buf, NULL);
        slot->buf = VK_NULL_HANDLE;
    }
    if (slot->mem != VK_NULL_HANDLE) {
        vkFreeMemory(ctx->device, slot->mem, NULL);
        slot->mem = VK_NULL_HANDLE;
    }
    slot->valid     = false;
    slot->alloc_raw = NULL;
    slot->alloc_sz  = 0;
    slot->bda       = 0;
    slot->last_use  = 0;
}

void vk_hybrid_destroy_all_imports(VkHybridContext* ctx) {
    if (ctx->device == VK_NULL_HANDLE) {
        return;
    }
    for (uint32_t i = 0; i < VK_HOST_IMPORT_SLOTS; i++) {
        destroy_import_slot(ctx, &ctx->imports[i]);
    }
    ctx->import_lru_clock = 0;
}

bool vk_hybrid_resolve_host_bda(VkHybridContext* ctx, const uint8_t* alloc_raw, size_t alloc_sz,
                                const uint8_t* ptr, bool* pinned, uint64_t* out_bda, bool* out_hit) {
    if (!alloc_raw || alloc_sz == 0 || ptr < alloc_raw) {
        return false;
    }
    const uintptr_t align = (uintptr_t)ctx->ext_mem_host_align;
    if (align == 0 || ((uintptr_t)alloc_raw & (align - 1)) != 0) {
        return false;
    }
    const size_t off = (size_t)(ptr - alloc_raw);
    if ((off & 3u) != 0 || off >= alloc_sz) {
        return false;
    }

    pthread_mutex_lock(&ctx->import_lock);
    ctx->import_lru_clock++;
    uint32_t found = UINT32_MAX;
    for (uint32_t i = 0; i < VK_HOST_IMPORT_SLOTS; i++) {
        if (ctx->imports[i].valid && ctx->imports[i].alloc_raw == alloc_raw) {
            if (ctx->imports[i].alloc_sz == alloc_sz) {
                found = i;
                break;
            }
            destroy_import_slot(ctx, &ctx->imports[i]);
        }
    }
    if (found != UINT32_MAX) {
        ctx->imports[found].last_use = ctx->import_lru_clock;
        if (pinned) pinned[found] = true;
        if (out_hit) *out_hit = true;
    } else {
        uint32_t victim  = UINT32_MAX;
        uint64_t best_lu = UINT64_MAX;
        for (uint32_t i = 0; i < VK_HOST_IMPORT_SLOTS; i++) {
            if (pinned && pinned[i]) continue;
            if (!ctx->imports[i].valid) {
                victim = i;
                break;
            }
            if (ctx->imports[i].last_use < best_lu) {
                best_lu = ctx->imports[i].last_use;
                victim  = i;
            }
        }
        if (victim == UINT32_MAX) {
            pthread_mutex_unlock(&ctx->import_lock);
            return false;
        }
        if (ctx->imports[victim].valid) {
            destroy_import_slot(ctx, &ctx->imports[victim]);
        }
        VkBuffer       buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint64_t       bda = 0;
        if (!vk_hybrid_import_host_buffer(ctx, alloc_raw, alloc_sz, &buf, &mem, &bda)) {
            pthread_mutex_unlock(&ctx->import_lock);
            return false;
        }
        ctx->imports[victim].valid     = true;
        ctx->imports[victim].alloc_raw = alloc_raw;
        ctx->imports[victim].alloc_sz  = alloc_sz;
        ctx->imports[victim].buf       = buf;
        ctx->imports[victim].mem       = mem;
        ctx->imports[victim].bda       = bda;
        ctx->imports[victim].last_use  = ctx->import_lru_clock;
        if (pinned) pinned[victim] = true;
        found = victim;
        if (out_hit) *out_hit = false;
    }
    *out_bda = ctx->imports[found].bda + (uint64_t)off;
    pthread_mutex_unlock(&ctx->import_lock);
    return true;
}

bool vk_hybrid_sync_init(VkHybridContext* ctx, VkHybridSync* s, uint32_t query_count) {
    if (s->ready) {
        return true;
    }
    VkCommandPoolCreateInfo pci = {0};
    pci.sType                   = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags                   = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex        = ctx->queue_family;
    if (vkCreateCommandPool(ctx->device, &pci, NULL, &s->cmd_pool) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType                       = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool                 = s->cmd_pool;
    cbai.level                       = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount          = 1;
    if (vkAllocateCommandBuffers(ctx->device, &cbai, &s->cmd_buf) != VK_SUCCESS) {
        vk_hybrid_sync_destroy(ctx, s);
        return false;
    }
    VkFenceCreateInfo fci = {0};
    fci.sType             = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx->device, &fci, NULL, &s->fence) != VK_SUCCESS) {
        vk_hybrid_sync_destroy(ctx, s);
        return false;
    }
    if (ctx->enable_stats && ctx->has_timestamps && query_count > 0) {
        VkQueryPoolCreateInfo qpci = {0};
        qpci.sType                 = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType             = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount            = query_count;
        if (vkCreateQueryPool(ctx->device, &qpci, NULL, &s->query_pool) != VK_SUCCESS) {
            s->query_pool = VK_NULL_HANDLE;
        }
    }
    s->query_count = query_count;
    s->ready       = true;
    return true;
}

void vk_hybrid_sync_destroy(VkHybridContext* ctx, VkHybridSync* s) {
    if (ctx->device != VK_NULL_HANDLE) {
        if (s->query_pool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(ctx->device, s->query_pool, NULL);
            s->query_pool = VK_NULL_HANDLE;
        }
        if (s->fence != VK_NULL_HANDLE) {
            vkDestroyFence(ctx->device, s->fence, NULL);
            s->fence = VK_NULL_HANDLE;
        }
        if (s->cmd_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(ctx->device, s->cmd_pool, NULL);
            s->cmd_pool = VK_NULL_HANDLE;
        }
    }
    s->cmd_buf = VK_NULL_HANDLE;
    s->ready   = false;
}

VkResult vk_hybrid_queue_submit(VkHybridContext* ctx, VkCommandBuffer cmd, VkFence fence) {
    VkSubmitInfo si       = {0};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cmd;
    pthread_mutex_lock(&ctx->queue_lock);
    VkResult res = vkQueueSubmit(ctx->queue, 1, &si, fence);
    pthread_mutex_unlock(&ctx->queue_lock);
    return res;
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
    pthread_mutex_init(&ctx->queue_lock, NULL);
    pthread_mutex_init(&ctx->import_lock, NULL);
    pthread_mutex_init(&ctx->cdef.sync.lock, NULL);
    pthread_mutex_init(&ctx->mctf.sync.lock, NULL);
    pthread_mutex_init(&ctx->tpl.sync.lock, NULL);
    pthread_mutex_init(&ctx->pa.sync.lock, NULL);
    pthread_mutex_init(&ctx->me.sync.lock, NULL);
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

    VkPhysicalDeviceBufferDeviceAddressFeatures fbda = {0};
    fbda.sType                                       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    VkPhysicalDevice8BitStorageFeatures f8 = {0};
    f8.sType                               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    f8.pNext                               = &fbda;
    VkPhysicalDeviceFeatures2 f2           = {0};
    f2.sType                               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext                               = &f8;
    vkGetPhysicalDeviceFeatures2(ctx->phys_dev, &f2);
    ctx->has_int64     = f2.features.shaderInt64 == VK_TRUE;
    ctx->has_int8_ssbo = f8.storageBuffer8BitAccess == VK_TRUE;
    ctx->has_bda       = fbda.bufferDeviceAddress == VK_TRUE;

    if (!ctx->has_int64 || !ctx->has_int8_ssbo) {
        fprintf(stderr, "[vk_hybrid] Device '%s' lacks shaderInt64/storageBuffer8BitAccess, falling back to CPU.\n",
                ctx->device_name);
        vk_hybrid_destroy(ctx);
        return NULL;
    }

    // Detect VK_EXT_external_memory_host for zero-copy host frame imports
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(ctx->phys_dev, NULL, &ext_count, NULL);
    bool has_ext_host_prop = false;
    if (ext_count > 0) {
        VkExtensionProperties* exts = (VkExtensionProperties*)calloc(ext_count, sizeof(VkExtensionProperties));
        if (exts) {
            vkEnumerateDeviceExtensionProperties(ctx->phys_dev, NULL, &ext_count, exts);
            for (uint32_t e = 0; e < ext_count; e++) {
                if (strcmp(exts[e].extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
                    has_ext_host_prop = true;
                    break;
                }
            }
            free(exts);
        }
    }
    if (has_ext_host_prop && ctx->has_bda) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT ehp = {0};
        ehp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p2 = {0};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &ehp;
        vkGetPhysicalDeviceProperties2(ctx->phys_dev, &p2);
        ctx->ext_mem_host_align = ehp.minImportedHostPointerAlignment;
        ctx->has_ext_mem_host   = (ctx->ext_mem_host_align > 0 && ctx->ext_mem_host_align <= 4096u);
    }

    float                   qprio = 1.0f;
    VkDeviceQueueCreateInfo qci   = {0};
    qci.sType                     = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex          = ctx->queue_family;
    qci.queueCount                = 1;
    qci.pQueuePriorities          = &qprio;

    VkPhysicalDeviceBufferDeviceAddressFeatures en_bda = {0};
    en_bda.sType                                       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    en_bda.bufferDeviceAddress                         = ctx->has_bda ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceShaderIntegerDotProductFeatures en_dp = {0};
    en_dp.sType                                           = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    en_dp.pNext                                           = &en_bda;
    en_dp.shaderIntegerDotProduct                         = VK_TRUE;

    VkPhysicalDevice8BitStorageFeatures en_f8 = {0};
    en_f8.sType                               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    en_f8.pNext                               = &en_dp;
    en_f8.storageBuffer8BitAccess             = VK_TRUE;
    VkPhysicalDeviceFeatures en_f             = {0};
    en_f.shaderInt64                          = VK_TRUE;

    const char* enabled_exts[1] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
    VkDeviceCreateInfo dci      = {0};
    dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext                   = &en_f8;
    dci.queueCreateInfoCount    = 1;
    dci.pQueueCreateInfos       = &qci;
    dci.pEnabledFeatures        = &en_f;
    if (ctx->has_ext_mem_host) {
        dci.enabledExtensionCount   = 1;
        dci.ppEnabledExtensionNames = enabled_exts;
    }
    if (vkCreateDevice(ctx->phys_dev, &dci, NULL, &ctx->device) != VK_SUCCESS) {
        fprintf(stderr, "[vk_hybrid] vkCreateDevice failed, falling back to CPU.\n");
        vk_hybrid_destroy(ctx);
        return NULL;
    }
    if (ctx->has_ext_mem_host) {
        ctx->pfn_get_host_ptr_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(
            ctx->device, "vkGetMemoryHostPointerPropertiesEXT");
        ctx->pfn_get_buf_addr = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(
            ctx->device, "vkGetBufferDeviceAddress");
        if (!ctx->pfn_get_host_ptr_props || !ctx->pfn_get_buf_addr) {
            ctx->has_ext_mem_host = false;
        }
    }

    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);

    fprintf(stderr, "[vk_hybrid] Initialized device: %s (int64=1, int8_ssbo=1, bda=%d, ext_host=%d, timestamps=%d, per_stage_sync=1)\n",
            ctx->device_name,
            ctx->has_bda ? 1 : 0,
            ctx->has_ext_mem_host ? 1 : 0,
            (ctx->enable_stats && ctx->has_timestamps) ? 1 : 0);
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

    if (ctx->enable_stats && ctx->stats.tpl_dispatches > 0) {
        double n = (double)ctx->stats.tpl_dispatches;
        fprintf(stderr,
                "[vk_hybrid stats] TPL: %llu frames (avg %.1f blocks) | "
                "upload=%.2fms (%.3fms/f) gpu=%.2fms (%.3fms/f) wait=%.2fms (%.3fms/f) readback=%.2fms (%.3fms/f)\n",
                (unsigned long long)ctx->stats.tpl_dispatches,
                (double)ctx->stats.tpl_blocks / n,
                ctx->stats.tpl_upload_ms,
                ctx->stats.tpl_upload_ms / n,
                ctx->stats.tpl_gpu_ms,
                ctx->stats.tpl_gpu_ms / n,
                ctx->stats.tpl_wait_ms,
                ctx->stats.tpl_wait_ms / n,
                ctx->stats.tpl_readback_ms,
                ctx->stats.tpl_readback_ms / n);
    }

    if (ctx->enable_stats && ctx->stats.pa_dispatches > 0) {
        double n = (double)ctx->stats.pa_dispatches;
        fprintf(stderr,
                "[vk_hybrid stats] PA: %llu frames | "
                "upload=%.2fms (%.3fms/f) gpu=%.2fms (%.3fms/f) wait=%.2fms (%.3fms/f) readback=%.2fms (%.3fms/f)\n",
                (unsigned long long)ctx->stats.pa_dispatches,
                ctx->stats.pa_upload_ms,
                ctx->stats.pa_upload_ms / n,
                ctx->stats.pa_gpu_ms,
                ctx->stats.pa_gpu_ms / n,
                ctx->stats.pa_wait_ms,
                ctx->stats.pa_wait_ms / n,
                ctx->stats.pa_readback_ms,
                ctx->stats.pa_readback_ms / n);
    }

    if (ctx->enable_stats && ctx->stats.me_dispatches > 0) {
        double n = (double)ctx->stats.me_dispatches;
        fprintf(stderr,
                "[vk_hybrid stats] ME_HME_L0: %llu frames (avg %.1f tasks) | "
                "upload=%.2fms (%.3fms/f) gpu=%.2fms (%.3fms/f) wait=%.2fms (%.3fms/f) readback=%.2fms (%.3fms/f)\n",
                (unsigned long long)ctx->stats.me_dispatches,
                (double)ctx->stats.me_tasks / n,
                ctx->stats.me_upload_ms,
                ctx->stats.me_upload_ms / n,
                ctx->stats.me_gpu_ms,
                ctx->stats.me_gpu_ms / n,
                ctx->stats.me_wait_ms,
                ctx->stats.me_wait_ms / n,
                ctx->stats.me_readback_ms,
                ctx->stats.me_readback_ms / n);
    }

    if (ctx->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(ctx->device);
        vk_hybrid_me_destroy(ctx);
        vk_hybrid_pa_destroy(ctx);
        vk_hybrid_tpl_destroy(ctx);
        vk_hybrid_mctf_destroy(ctx);
        vk_hybrid_cdef_destroy(ctx);
        vk_hybrid_destroy_all_imports(ctx);
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(ctx->instance, NULL);
    }
    pthread_mutex_destroy(&ctx->me.sync.lock);
    pthread_mutex_destroy(&ctx->pa.sync.lock);
    pthread_mutex_destroy(&ctx->tpl.sync.lock);
    pthread_mutex_destroy(&ctx->mctf.sync.lock);
    pthread_mutex_destroy(&ctx->cdef.sync.lock);
    pthread_mutex_destroy(&ctx->import_lock);
    pthread_mutex_destroy(&ctx->queue_lock);
    free(ctx);
}

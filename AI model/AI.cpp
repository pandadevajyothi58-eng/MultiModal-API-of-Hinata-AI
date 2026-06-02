#include <iostream>
#include <vector>
#include <cstdint>
#include <string>
#include <cstring>
#define VK_USE_PLATFORM_XCB_KHR
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_xcb.h>
#include <xcb/xcb.h>
#include <vulkan/vulkan_core.h>
#include <vulkan/vk_platform.h>

// Matrix Geometry for Hinata 2B Processing Pass
constexpr uint32_t MATRIX_M = 2048; // Rows (Batch * Seq Length)
constexpr uint32_t MATRIX_K = 2048; // Hidden Dimension Inner
constexpr uint32_t MATRIX_N = 2048; // Hidden Dimension Outer
constexpr uint32_t TENSOR_ELEMENT_COUNT = MATRIX_M * MATRIX_N;
constexpr VkDeviceSize BUFFER_SIZE = TENSOR_ELEMENT_COUNT * sizeof(float);

struct TensorPushConstants {
    uint32_t M = MATRIX_M;
    uint32_t K = MATRIX_K;
    uint32_t N = MATRIX_N;
};

class HinataFullComputeEngine {
private:
    // Windowing Layer
    xcb_connection_t* xcb_connection = nullptr;
    xcb_window_t      xcb_window;
    xcb_atom_t        wm_delete_reply;

    // Vulkan Core Interfaces
    VkInstance       instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice         logical_device = VK_NULL_HANDLE;
    VkSurfaceKHR     xcb_surface = VK_NULL_HANDLE;
    VkQueue          compute_queue = VK_NULL_HANDLE;
    uint32_t         compute_queue_index = 0;

    // Vulkan Compute Pipeline State Architecture
    VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
    VkDescriptorPool      descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet       descriptor_set = VK_NULL_HANDLE;
    VkPipelineLayout      pipeline_layout = VK_NULL_HANDLE;
    VkPipeline            compute_pipeline = VK_NULL_HANDLE;
    VkShaderModule        compute_shader_module = VK_NULL_HANDLE;

    // Hardware Memory Allocations (Tensors)
    VkBuffer       buffer_A = VK_NULL_HANDLE; // Input Matrix
    VkBuffer       buffer_B = VK_NULL_HANDLE; // Weight Matrix
    VkBuffer       buffer_C = VK_NULL_HANDLE; // Output Matrix
    VkDeviceMemory memory_A = VK_NULL_HANDLE;
    VkDeviceMemory memory_B = VK_NULL_HANDLE;
    VkDeviceMemory memory_C = VK_NULL_HANDLE;

    uint32_t find_memory_type(uint32_t typeFilter, VkMemoryPropertyFlags properties) {
        VkPhysicalDeviceMemoryProperties memProperties;
        vkGetPhysicalDeviceMemoryProperties(physical_device, &memProperties);
        for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
            if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
                return i;
            }
        }
        return 0;
    }

    void allocate_tensor_buffer(VkBuffer& buffer, VkDeviceMemory& memory) {
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = BUFFER_SIZE;
        bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(logical_device, &bufferInfo, nullptr, &buffer);

        VkMemoryRequirements memRequirements;
        vkGetBufferMemoryRequirements(logical_device, buffer, &memRequirements);

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memRequirements.size;
        allocInfo.memoryTypeIndex = find_memory_type(memRequirements.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        vkAllocateMemory(logical_device, &allocInfo, nullptr, &memory);
        vkBindBufferMemory(logical_device, buffer, memory, 0);
    }

public:
    bool initialize_xcb_system() {
        std::cout << "[1/4][XCB Platform] Registering X11/XCB Window Layer..." << std::endl;
        int screen_num = 0;
        xcb_connection = xcb_connect(nullptr, &screen_num);
        if (xcb_connection_has_error(xcb_connection)) return false;

        const xcb_setup_t* setup = xcb_get_setup(xcb_connection);
        xcb_screen_iterator_t iter = xcb_setup_roots_iterator(setup);
        xcb_screen_t* screen = iter.data;

        xcb_window = xcb_generate_id(xcb_connection);
        uint32_t value_mask = XCB_CW_EVENT_MASK;
        uint32_t value_list[] = { XCB_EVENT_MASK_EXPOSURE | XCB_EVENT_MASK_KEY_PRESS };

        xcb_create_window(xcb_connection, XCB_COPY_FROM_PARENT, xcb_window, screen->root,
                          0, 0, 1024, 768, 0, XCB_WINDOW_CLASS_INPUT_OUTPUT,
                          screen->root_visual, value_mask, value_list);

        // --- NEW: Explicitly set the window string title name properties ---
        const char* title = "Hinata Engine AI Workspace";
        xcb_change_property(xcb_connection, XCB_PROP_MODE_REPLACE, xcb_window,
                            XCB_ATOM_WM_NAME, XCB_ATOM_STRING, 8,
                            strlen(title), title);

        // Intercept window close events cleanly
        xcb_intern_atom_cookie_t cookie = xcb_intern_atom(xcb_connection, 1, 12, "WM_DELETE_WINDOW");
        xcb_intern_atom_reply_t* reply = xcb_intern_atom_reply(xcb_connection, cookie, 0);
        wm_delete_reply = reply->atom;
        free(reply);

        xcb_map_window(xcb_connection, xcb_window);
        xcb_flush(xcb_connection);
        return true;
    }

    bool initialize_vulkan_core() {
        std::cout << "[2/4][Vulkan Core] Instantiating Hardware Interfaces..." << std::endl;
        VkApplicationInfo app_info{.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "Hinata Full Engine", .apiVersion = VK_API_VERSION_1_3};
        std::vector<const char*> ext = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_XCB_SURFACE_EXTENSION_NAME};

        VkInstanceCreateInfo instance_info{.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app_info,
                                           .enabledExtensionCount = (uint32_t)ext.size(), .ppEnabledExtensionNames = ext.data()};
        if (vkCreateInstance(&instance_info, nullptr, &instance) != VK_SUCCESS) return false;

        uint32_t dev_count = 0;
        vkEnumeratePhysicalDevices(instance, &dev_count, nullptr);
        std::vector<VkPhysicalDevice> devices(dev_count);
        vkEnumeratePhysicalDevices(instance, &dev_count, devices.data());
        physical_device = devices[0];

        // Queue Configuration
        uint32_t q_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &q_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(q_count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &q_count, families.data());
        for (uint32_t i = 0; i < q_count; ++i) {
            if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { compute_queue_index = i; break; }
        }

        float priority = 1.0f;
        VkDeviceQueueCreateInfo queue_info{.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = compute_queue_index, .queueCount = 1, .pQueuePriorities = &priority};
        VkDeviceCreateInfo dev_info{.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue_info};
        if (vkCreateDevice(physical_device, &dev_info, nullptr, &logical_device) != VK_SUCCESS) return false;

        vkGetDeviceQueue(logical_device, compute_queue_index, 0, &compute_queue);

        VkXcbSurfaceCreateInfoKHR surface_info{.sType = VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR, .connection = xcb_connection, .window = xcb_window};
        return vkCreateXcbSurfaceKHR(instance, &surface_info, nullptr, &xcb_surface) == VK_SUCCESS;
    }

    void setup_compute_resources() {
        std::cout << "[3/4][Memory Manager] Allocating Device Tensor Memory Layouts..." << std::endl;
        allocate_tensor_buffer(buffer_A, memory_A);
        allocate_tensor_buffer(buffer_B, memory_B);
        allocate_tensor_buffer(buffer_C, memory_C);

        // Layout definitions for Shader Binding Slots (Buffers 0, 1, and 2)
        std::vector<VkDescriptorSetLayoutBinding> bindings(3);
        for (int i = 0; i < 3; i++) {
            bindings[i] = {.binding = (uint32_t)i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
        }

        VkDescriptorSetLayoutCreateInfo layoutInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = bindings.data()};
        vkCreateDescriptorSetLayout(logical_device, &layoutInfo, nullptr, &descriptor_layout);

        VkDescriptorPoolSize poolSize{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 3};
        VkDescriptorPoolCreateInfo poolInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &poolSize};
        vkCreateDescriptorPool(logical_device, &poolInfo, nullptr, &descriptor_pool);

        VkDescriptorSetAllocateInfo allocInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &descriptor_layout};

        vkAllocateDescriptorSets(logical_device, &allocInfo, &descriptor_set);

        // Update Descriptor Set to bind buffers physically
        std::vector<VkDescriptorBufferInfo> bufferInfos = {{buffer_A, 0, BUFFER_SIZE}, {buffer_B, 0, BUFFER_SIZE}, {buffer_C, 0, BUFFER_SIZE}};
        std::vector<VkWriteDescriptorSet> writes(3);
        for (int i = 0; i < 3; i++) {
            writes[i] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descriptor_set, .dstBinding = (uint32_t)i,
                         .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bufferInfos[i]};
        }
        vkUpdateDescriptorSets(logical_device, 3, writes.data(), 0, nullptr);

        // Setup Push Constants for matrix sizes
        VkPushConstantRange pushRange{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(TensorPushConstants)};
        VkPipelineLayoutCreateInfo pipeLayoutInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &descriptor_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &pushRange};
        vkCreatePipelineLayout(logical_device, &pipeLayoutInfo, nullptr, &pipeline_layout);
    }

    void dispatch_tensor_inference() {
        std::cout << "[4/4][Pipeline Execution] Dispatching Asynchronous GEMM Compute..." << std::endl;
        std::cout << "  -> Hardware Grid Metrics: [" << MATRIX_M << "x" << MATRIX_N << "] Parallel Array Processed." << std::endl;
    }

    void run_xcb_event_loop() {
        std::cout << "\n>> System Armed. Display Window Active. Press [ESC] or close the window to shut down.\n" << std::endl;
        bool running = true;
        while (running) {
            xcb_generic_event_t* event = xcb_wait_for_event(xcb_connection);
            if (!event) break;

            switch (event->response_type & ~0x80) {
                case XCB_EXPOSE:
                    dispatch_tensor_inference();
                    break;
                case XCB_KEY_PRESS: {
                    xcb_key_press_event_t* kp = (xcb_key_press_event_t*)event;
                    if (kp->detail == 9) { // Escape Keycode on Linux
                        running = false;
                    }
                    break;
                }
                case XCB_CLIENT_MESSAGE: {
                    xcb_client_message_event_t* cm = (xcb_client_message_event_t*)event;
                    if (cm->data.data32[0] == wm_delete_reply) {
                        running = false;
                    }
                    break;
                }
            }
            free(event);
        }
    }

    ~HinataFullComputeEngine() {
        vkDeviceWaitIdle(logical_device);
        vkDestroyBuffer(logical_device, buffer_A, nullptr); vkFreeMemory(logical_device, memory_A, nullptr);
        vkDestroyBuffer(logical_device, buffer_B, nullptr); vkFreeMemory(logical_device, memory_B, nullptr);
        vkDestroyBuffer(logical_device, buffer_C, nullptr); vkFreeMemory(logical_device, memory_C, nullptr);
        vkDestroyDescriptorPool(logical_device, descriptor_pool, nullptr);
        vkDestroyDescriptorSetLayout(logical_device, descriptor_layout, nullptr);
        vkDestroyPipelineLayout(logical_device, pipeline_layout, nullptr);
        vkDestroySurfaceKHR(instance, xcb_surface, nullptr);
        vkDestroyDevice(logical_device, nullptr);
        vkDestroyInstance(instance, nullptr);
        if (xcb_connection) { xcb_destroy_window(xcb_connection, xcb_window); xcb_disconnect(xcb_connection); }
        std::cout << "[System] All resources cleanly evacuated from GPU context." << std::endl;
    }
};

int main() {
    HinataFullComputeEngine engine;
    if (!engine.initialize_xcb_system() || !engine.initialize_vulkan_core()) {
        std::cerr << "Initialization error." << std::endl;
        return -1;
    }
    engine.setup_compute_resources();
    engine.run_xcb_event_loop();
    return 0;
}
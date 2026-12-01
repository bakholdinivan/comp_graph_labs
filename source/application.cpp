#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <initializer_list>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include <imgui.h>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

namespace application {

namespace {

struct Vertex {
	float position[3];
	float normal[3];
	float tex_coord[2];
};

struct Mat4 {
	float value[16]{};
};

struct Vec3 {
	float x;
	float y;
	float z;
};

struct SceneUniforms {
	Mat4 view_projection;
	Mat4 light_view_projection;
	float camera_position[4];
	float light_direction[4];
	float light_color_intensity[4];
	float ambient[4];
	uint32_t point_light_count;
	uint32_t spot_light_count;
	float shadow_bias;
	uint32_t padding[3]{};
};

struct PointLight {
	float position[4];
	float color_intensity[4];
};

struct SpotLight {
	float position[4];
	float direction[4];
	float color_intensity[4];
	float cone_angles[4];
};

struct ModelUniforms {
	Mat4 model;
	float material_albedo[4];
	float material_specular_shininess[4];
};

struct VisualVertex {
	float position[3];
	float color[3];
};

struct VisualPushConstants {
	Mat4 mvp;
	float color[4];
};

struct Mesh {
	std::vector<Vertex> vertices;
	std::vector<uint16_t> indices;
};

struct SceneObject {
	float position[3];
	float rotation[3];
	float scale[3];
	float color[3];
	float albedo[3];
	float specular[3];
	float shininess;
};

constexpr size_t object_count = 3;
constexpr size_t model_count = object_count + 1;
constexpr uint32_t shadow_map_size = 2048;
constexpr size_t max_point_lights = 16;
constexpr size_t max_spot_lights = 16;
constexpr size_t visualization_cone_segments = 16;
constexpr size_t visualization_cone_rings = 3;
constexpr float max_spotlight_angle = 45.0f;
constexpr float visualization_cone_length = 1.0f;

VkPipeline pipeline = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline visual_pipeline = VK_NULL_HANDLE;
VkPipeline line_pipeline = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
VkPipelineLayout visual_pipeline_layout = VK_NULL_HANDLE;
std::array<VkDescriptorSetLayout, 2> descriptor_set_layouts{};
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkBuffer scene_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation scene_uniform_allocation = VK_NULL_HANDLE;
VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;
VkBuffer model_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation model_uniform_allocation = VK_NULL_HANDLE;
VkDescriptorSet model_descriptor_set = VK_NULL_HANDLE;
VkDeviceSize model_uniform_stride = 0;
VkImage texture_image = VK_NULL_HANDLE;
VmaAllocation texture_image_allocation = VK_NULL_HANDLE;
VkImageView texture_image_view = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;
VkBuffer point_light_buffer = VK_NULL_HANDLE;
VmaAllocation point_light_allocation = VK_NULL_HANDLE;
VkBuffer spot_light_buffer = VK_NULL_HANDLE;
VmaAllocation spot_light_allocation = VK_NULL_HANDLE;
VkBuffer visual_line_buffer = VK_NULL_HANDLE;
VmaAllocation visual_line_allocation = VK_NULL_HANDLE;
uint32_t visual_line_vertex_count = 0;
VkShaderModule vertex_shader = VK_NULL_HANDLE;
VkShaderModule fragment_shader = VK_NULL_HANDLE;
VkShaderModule visual_vertex_shader = VK_NULL_HANDLE;
VkShaderModule visual_fragment_shader = VK_NULL_HANDLE;
VkShaderModule line_vertex_shader = VK_NULL_HANDLE;
VkShaderModule line_fragment_shader = VK_NULL_HANDLE;
VkShaderModule shadow_vertex_shader = VK_NULL_HANDLE;
VkImage shadow_image = VK_NULL_HANDLE;
VmaAllocation shadow_image_allocation = VK_NULL_HANDLE;
VkImageView shadow_image_view = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;
bool shadow_image_initialized = false;
VkBuffer vertex_buffer = VK_NULL_HANDLE;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;
VkBuffer floor_vertex_buffer = VK_NULL_HANDLE;
VkBuffer floor_index_buffer = VK_NULL_HANDLE;
VmaAllocation floor_vertex_allocation = VK_NULL_HANDLE;
VmaAllocation floor_index_allocation = VK_NULL_HANDLE;
uint32_t floor_index_count = 0;
VkBuffer marker_vertex_buffer = VK_NULL_HANDLE;
VmaAllocation marker_vertex_allocation = VK_NULL_HANDLE;
std::array<SceneObject, object_count> objects = {{
	{ { -1.8f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.8f, 0.8f, 0.8f },
	  { 1.0f, 0.25f, 0.2f }, { 0.8f, 0.2f, 0.15f }, { 1.0f, 1.0f, 1.0f }, 32.0f },
	{ { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.8f, 0.8f, 0.8f },
	  { 0.2f, 1.0f, 0.35f }, { 0.15f, 0.8f, 0.25f }, { 1.0f, 1.0f, 1.0f }, 32.0f },
	{ { 1.8f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.8f, 0.8f, 0.8f },
	  { 0.25f, 0.45f, 1.0f }, { 0.15f, 0.35f, 0.9f }, { 1.0f, 1.0f, 1.0f }, 32.0f },
}};
uint32_t index_count = 0;
double animation_time = 0.0;
double previous_time = 0.0;
bool animation_playing = true;
bool perspective_projection = true;
bool show_light_visualization = true;
float animation_speed = 1.0f;
float trajectory_radius = 1.0f;
float trajectory_height = 0.5f;
float camera_position[3] = { 0.0f, 0.0f, 5.0f };
float camera_rotation[2] = { -90.0f, 0.0f };
float camera_fov = 60.0f;
float light_direction[3] = { -0.5f, -1.0f, -0.5f };
float light_color[3] = { 1.0f, 0.95f, 0.8f };
float light_intensity = 1.0f;
float ambient_color[3] = { 0.08f, 0.08f, 0.08f };
float shadow_area = 8.0f;
float shadow_depth_bias = 0.0025f;
std::vector<PointLight> point_lights = {
	{ { -2.0f, 1.5f, 2.0f, 1.0f }, { 1.0f, 0.35f, 0.2f, 8.0f } },
	{ { 2.0f, 1.0f, 1.0f, 1.0f }, { 0.2f, 0.45f, 1.0f, 8.0f } },
};
std::vector<SpotLight> spot_lights = {
	{ { 0.0f, 2.5f, 2.5f, 1.0f }, { 0.0f, -0.7f, -1.0f, 0.0f },
	  { 1.0f, 0.8f, 0.25f, 18.0f }, { 18.0f, 30.0f, 0.0f, 0.0f } },
};

Mat4 identity() {
	Mat4 result{};
	result.value[0] = result.value[5] = result.value[10] = result.value[15] = 1.0f;
	return result;
}

Mat4 multiply(const Mat4& left, const Mat4& right) {
	Mat4 result{};
	for (int column = 0; column < 4; ++column) {
		for (int row = 0; row < 4; ++row) {
			for (int i = 0; i < 4; ++i) {
				result.value[column * 4 + row] +=
					left.value[i * 4 + row] * right.value[column * 4 + i];
			}
		}
	}
	return result;
}

Mat4 perspective(float aspect_ratio) {
	const float f = 1.0f / std::tan(0.5f * camera_fov * 0.0174532925f);
	Mat4 result{};
	result.value[0] = f / aspect_ratio;
	result.value[5] = -f;
	result.value[10] = -100.1f / 99.9f;
	result.value[11] = -1.0f;
	result.value[14] = -(2.0f * 0.1f * 100.0f) / 99.9f;
	return result;
}

Vec3 subtract(Vec3 left, Vec3 right) {
	return { left.x - right.x, left.y - right.y, left.z - right.z };
}

float dot(Vec3 left, Vec3 right) {
	return left.x * right.x + left.y * right.y + left.z * right.z;
}

Vec3 cross(Vec3 left, Vec3 right) {
	return {
		left.y * right.z - left.z * right.y,
		left.z * right.x - left.x * right.z,
		left.x * right.y - left.y * right.x,
	};
}

Vec3 normalize(Vec3 value) {
	const float length = std::sqrt(dot(value, value));
	if (length <= 0.00001f) {
		return { 0.0f, 0.0f, 0.0f };
	}
	return { value.x / length, value.y / length, value.z / length };
}

Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 up) {
	const Vec3 forward = normalize(subtract(target, eye));
	const Vec3 side = normalize(cross(forward, up));
	const Vec3 corrected_up = cross(side, forward);
	Mat4 result = identity();
	result.value[0] = side.x;
	result.value[1] = corrected_up.x;
	result.value[2] = -forward.x;
	result.value[4] = side.y;
	result.value[5] = corrected_up.y;
	result.value[6] = -forward.y;
	result.value[8] = side.z;
	result.value[9] = corrected_up.z;
	result.value[10] = -forward.z;
	result.value[12] = -dot(side, eye);
	result.value[13] = -dot(corrected_up, eye);
	result.value[14] = dot(forward, eye);
	return result;
}

Vec3 cameraForward() {
	const float yaw = camera_rotation[0] * 0.0174532925f;
	const float pitch = camera_rotation[1] * 0.0174532925f;
	return normalize({
		std::cos(pitch) * std::cos(yaw),
		std::sin(pitch),
		std::cos(pitch) * std::sin(yaw),
	});
}

Mat4 translation(float x, float y, float z) {
	Mat4 result = identity();
	result.value[12] = x;
	result.value[13] = y;
	result.value[14] = z;
	return result;
}

Mat4 rotation(float angle) {
	Mat4 result = identity();
	const float c = std::cos(angle);
	const float s = std::sin(angle);
	result.value[0] = c;
	result.value[2] = -s;
	result.value[8] = s;
	result.value[10] = c;
	return result;
}

Mat4 rotation_x(float angle) {
	Mat4 result = identity();
	const float c = std::cos(angle);
	const float s = std::sin(angle);
	result.value[5] = c;
	result.value[6] = s;
	result.value[9] = -s;
	result.value[10] = c;
	return result;
}

Mat4 rotation_y(float angle) {
	return rotation(angle);
}

Mat4 rotation_z(float angle) {
	Mat4 result = identity();
	const float c = std::cos(angle);
	const float s = std::sin(angle);
	result.value[0] = c;
	result.value[1] = s;
	result.value[4] = -s;
	result.value[5] = c;
	return result;
}

Mat4 scale(float x, float y, float z) {
	Mat4 result = identity();
	result.value[0] = x;
	result.value[5] = y;
	result.value[10] = z;
	return result;
}

Mat4 orthographic(float aspect_ratio) {
	const float half_height = 2.5f;
	const float half_width = half_height * aspect_ratio;
	const float near_plane = 0.1f;
	const float far_plane = 100.0f;
	Mat4 result = identity();
	result.value[0] = 1.0f / half_width;
	result.value[5] = -1.0f / half_height;
	result.value[10] = -1.0f / (far_plane - near_plane);
	result.value[14] = -near_plane / (far_plane - near_plane);
	return result;
}

Mat4 shadowOrthographic(float area) {
	const float near_plane = 0.1f;
	const float far_plane = 30.0f;
	Mat4 result = identity();
	result.value[0] = 2.0f / area;
	result.value[5] = -2.0f / area;
	result.value[10] = -1.0f / (far_plane - near_plane);
	result.value[14] = -near_plane / (far_plane - near_plane);
	return result;
}

std::vector<char> readFile(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		return {};
	}
	const std::streamsize size = file.tellg();
	std::vector<char> data(static_cast<size_t>(size));
	file.seekg(0);
	file.read(data.data(), size);
	return data;
}

VkShaderModule createShaderModule(const std::vector<char>& code) {
	if (code.empty() || code.size() % sizeof(uint32_t) != 0) {
		return VK_NULL_HANDLE;
	}
	const VkShaderModuleCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size(),
		.pCode = reinterpret_cast<const uint32_t*>(code.data()),
	};
	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &info, nullptr,
	                          &module) != VK_SUCCESS) {
		return VK_NULL_HANDLE;
	}
	return module;
}

Mesh createTruncatedTetrahedron() {
	using Point = std::array<float, 3>;
	const Point a{1, 1, 1};
	const Point b{1, -1, -1};
	const Point c{-1, 1, -1};
	const Point d{-1, -1, 1};
	const auto edge = [](const Point& first, const Point& second, float t) {
		return Point{
			first[0] * (1.0f - t) + second[0] * t,
			first[1] * (1.0f - t) + second[1] * t,
			first[2] * (1.0f - t) + second[2] * t,
		};
	};

	const Point points[] = {
		edge(a, b, 1.0f / 3.0f), edge(a, b, 2.0f / 3.0f),
		edge(a, c, 1.0f / 3.0f), edge(a, c, 2.0f / 3.0f),
		edge(a, d, 1.0f / 3.0f), edge(a, d, 2.0f / 3.0f),
		edge(b, c, 1.0f / 3.0f), edge(b, c, 2.0f / 3.0f),
		edge(b, d, 1.0f / 3.0f), edge(b, d, 2.0f / 3.0f),
		edge(c, d, 1.0f / 3.0f), edge(c, d, 2.0f / 3.0f),
	};

	Mesh mesh;
	for (const Point& point : points) {
		const Vec3 normal = normalize({ point[0], point[1], point[2] });
		mesh.vertices.push_back({
			.position = { point[0] * 0.65f, point[1] * 0.65f, point[2] * 0.65f },
			.normal = { normal.x, normal.y, normal.z },
			.tex_coord = {
				0.5f + 0.5f * point[0],
				0.5f + 0.5f * point[1],
			},
		});
	}

	const auto add_face = [&mesh](std::initializer_list<uint16_t> face) {
		const std::vector<uint16_t> polygon(face);
		for (size_t i = 1; i + 1 < polygon.size(); ++i) {
			mesh.indices.insert(mesh.indices.end(), {
				polygon[0], polygon[i], polygon[i + 1]
			});
		}
	};

	add_face({0, 2, 4});
	add_face({1, 8, 6});
	add_face({3, 10, 8});
	add_face({5, 11, 9});
	add_face({0, 1, 6, 7, 3, 2});
	add_face({2, 3, 10, 11, 5, 4});
	add_face({1, 0, 4, 5, 9, 8});
	add_face({7, 6, 8, 9, 11, 10});
	return mesh;
}

Mesh createFloor() {
	Mesh mesh;
	mesh.vertices = {
		{ { -6.0f, -1.0f, -6.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f } },
		{ {  6.0f, -1.0f, -6.0f }, { 0.0f, 1.0f, 0.0f }, { 6.0f, 0.0f } },
		{ {  6.0f, -1.0f,  6.0f }, { 0.0f, 1.0f, 0.0f }, { 6.0f, 6.0f } },
		{ { -6.0f, -1.0f,  6.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 6.0f } },
	};
	mesh.indices = { 0, 1, 2, 0, 2, 3 };
	return mesh;
}

VkFormat selectShadowFormat(VkPhysicalDevice physical_device) {
	const VkFormat candidates[] = {
		VK_FORMAT_D32_SFLOAT,
		VK_FORMAT_D16_UNORM,
		VK_FORMAT_D24_UNORM_S8_UINT,
	};
	for (VkFormat format : candidates) {
		VkFormatProperties properties{};
		vkGetPhysicalDeviceFormatProperties(physical_device, format, &properties);
		const VkFormatFeatureFlags required =
			VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
			VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
		if ((properties.optimalTilingFeatures & required) == required) {
			return format;
		}
	}
	return VK_FORMAT_UNDEFINED;
}

bool createShadowResources() {
	auto& context = graphics::internal::context;
	const VkFormat shadow_format = selectShadowFormat(context.physical_device);
	if (shadow_format == VK_FORMAT_UNDEFINED) {
		std::cerr << "No depth format supports shadow map sampling\n";
		return false;
	}
	const VkImageCreateInfo image_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = shadow_format,
		.extent = { shadow_map_size, shadow_map_size, 1 },
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
		         VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo allocation_info{
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};
	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
	                   &shadow_image, &shadow_image_allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image\n";
		return false;
	}
	const VkImageViewCreateInfo view_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = shadow_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = shadow_format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &shadow_image_view) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image view\n";
		return false;
	}
	const VkSamplerCreateInfo sampler_info{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
		.unnormalizedCoordinates = VK_FALSE,
	};
	if (vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow comparison sampler\n";
		return false;
	}
	return true;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
                  VmaAllocation* allocation, VkBuffer* buffer) {
	auto& context = graphics::internal::context;
	const VkBufferCreateInfo buffer_info{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo allocation_info{
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
	};
	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info, buffer,
	                    allocation, nullptr) != VK_SUCCESS) {
		return false;
	}
	if (data != nullptr &&
	    vmaCopyMemoryToAllocation(context.allocator, data, *allocation, 0, size) != VK_SUCCESS) {
		vmaDestroyBuffer(context.allocator, *buffer, *allocation);
		*buffer = VK_NULL_HANDLE;
		*allocation = VK_NULL_HANDLE;
		return false;
	}
	return true;
}

bool createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                       VmaAllocation* allocation, VkBuffer* buffer) {
	auto& context = graphics::internal::context;
	const VkBufferCreateInfo buffer_info{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo allocation_info{
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};
	return vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                       buffer, allocation, nullptr) == VK_SUCCESS;
}

bool copyBuffer(VkBuffer source, VkBuffer destination, VkDeviceSize size) {
	auto& context = graphics::internal::context;
	VkCommandPool command_pool = VK_NULL_HANDLE;
	const VkCommandPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &command_pool) != VK_SUCCESS) {
		return false;
	}
	VkCommandBuffer command_buffer = VK_NULL_HANDLE;
	const VkCommandBufferAllocateInfo allocate_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = command_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	if (vkAllocateCommandBuffers(context.device, &allocate_info, &command_buffer) != VK_SUCCESS) {
		vkDestroyCommandPool(context.device, command_pool, nullptr);
		return false;
	}
	const VkCommandBufferBeginInfo begin_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	if (vkBeginCommandBuffer(command_buffer, &begin_info) != VK_SUCCESS) {
		vkDestroyCommandPool(context.device, command_pool, nullptr);
		return false;
	}
	const VkBufferCopy copy{ .srcOffset = 0, .dstOffset = 0, .size = size };
	vkCmdCopyBuffer(command_buffer, source, destination, 1, &copy);
	vkEndCommandBuffer(command_buffer);
	const VkSubmitInfo submit_info{
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &command_buffer,
	};
	if (vkQueueSubmit(context.graphics_queue, 1, &submit_info, VK_NULL_HANDLE) != VK_SUCCESS) {
		vkDestroyCommandPool(context.device, command_pool, nullptr);
		return false;
	}
	vkQueueWaitIdle(context.graphics_queue);
	vkDestroyCommandPool(context.device, command_pool, nullptr);
	return true;
}

bool transitionAndCopyTexture(VkBuffer staging_buffer,
                              VkImage image,
                              uint32_t width,
                              uint32_t height) {
	auto& context = graphics::internal::context;
	VkCommandPool command_pool = VK_NULL_HANDLE;
	const VkCommandPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &command_pool) != VK_SUCCESS) {
		return false;
	}
	VkCommandBuffer command_buffer = VK_NULL_HANDLE;
	const VkCommandBufferAllocateInfo allocate_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = command_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	if (vkAllocateCommandBuffers(context.device, &allocate_info, &command_buffer) != VK_SUCCESS) {
		vkDestroyCommandPool(context.device, command_pool, nullptr);
		return false;
	}
	const VkCommandBufferBeginInfo begin_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(command_buffer, &begin_info);

	const VkImageMemoryBarrier undefined_to_transfer{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = 0,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	vkCmdPipelineBarrier(command_buffer,
	                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     0, 0, nullptr, 0, nullptr,
	                     1, &undefined_to_transfer);

	const VkBufferImageCopy copy_region{
		.bufferOffset = 0,
		.bufferRowLength = 0,
		.bufferImageHeight = 0,
		.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
		.imageOffset = { 0, 0, 0 },
		.imageExtent = { width, height, 1 },
	};
	vkCmdCopyBufferToImage(command_buffer, staging_buffer, image,
	                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
	                       1, &copy_region);

	const VkImageMemoryBarrier transfer_to_shader{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	vkCmdPipelineBarrier(command_buffer,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr,
	                     1, &transfer_to_shader);
	vkEndCommandBuffer(command_buffer);
	const VkSubmitInfo submit_info{
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &command_buffer,
	};
	if (vkQueueSubmit(context.graphics_queue, 1, &submit_info, VK_NULL_HANDLE) != VK_SUCCESS) {
		vkDestroyCommandPool(context.device, command_pool, nullptr);
		return false;
	}
	vkQueueWaitIdle(context.graphics_queue);
	vkDestroyCommandPool(context.device, command_pool, nullptr);
	return true;
}

bool createDescriptorResources() {
	auto& context = graphics::internal::context;
	const VkDescriptorSetLayoutBinding scene_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 3,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};
	const VkDescriptorSetLayoutCreateInfo scene_layout_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 4,
		.pBindings = scene_bindings,
	};
	if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr,
	                                 &descriptor_set_layouts[0]) != VK_SUCCESS) {
		return false;
	}

	const VkDescriptorSetLayoutBinding model_bindings[] = {
		{ .binding = 0,
		  .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		  .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
		{ .binding = 1,
		  .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		  .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
	};
	const VkDescriptorSetLayoutCreateInfo model_layout_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 2,
		.pBindings = model_bindings,
	};
	if (vkCreateDescriptorSetLayout(context.device, &model_layout_info, nullptr,
	                                 &descriptor_set_layouts[1]) != VK_SUCCESS) {
		return false;
	}

	const VkDescriptorPoolSize pool_sizes[] = {
		{ .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 },
		{ .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1 },
		{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
		{ .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 2 },
	};
	const VkDescriptorPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 2,
		.poolSizeCount = 4,
		.pPoolSizes = pool_sizes,
	};
	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
	                           &descriptor_pool) != VK_SUCCESS) {
		return false;
	}
	const VkDescriptorSetLayout layouts[] = {
		descriptor_set_layouts[0], descriptor_set_layouts[1]
	};
	VkDescriptorSet descriptor_sets[2]{};
	const VkDescriptorSetAllocateInfo allocate_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 2,
		.pSetLayouts = layouts,
	};
	if (vkAllocateDescriptorSets(context.device, &allocate_info, descriptor_sets) != VK_SUCCESS) {
		return false;
	}
	scene_descriptor_set = descriptor_sets[0];
	model_descriptor_set = descriptor_sets[1];
	const VkDescriptorBufferInfo scene_buffer_info{
		.buffer = scene_uniform_buffer,
		.offset = 0,
		.range = sizeof(SceneUniforms),
	};
	const VkDescriptorBufferInfo point_light_info{
		.buffer = point_light_buffer,
		.offset = 0,
		.range = sizeof(PointLight) * max_point_lights,
	};
	const VkDescriptorBufferInfo spot_light_info{
		.buffer = spot_light_buffer,
		.offset = 0,
		.range = sizeof(SpotLight) * max_spot_lights,
	};
	const VkDescriptorBufferInfo model_buffer_info{
		.buffer = model_uniform_buffer,
		.offset = 0,
		.range = sizeof(ModelUniforms),
	};
	const VkDescriptorImageInfo texture_info{
		.sampler = texture_sampler,
		.imageView = texture_image_view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	const VkDescriptorImageInfo shadow_info{
		.sampler = shadow_sampler,
		.imageView = shadow_image_view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
	};
	const VkWriteDescriptorSet writes[] = {
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		  .dstSet = scene_descriptor_set, .dstBinding = 0, .descriptorCount = 1,
		  .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		  .pBufferInfo = &scene_buffer_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		  .dstSet = scene_descriptor_set, .dstBinding = 1, .descriptorCount = 1,
		  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		  .pBufferInfo = &point_light_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		  .dstSet = scene_descriptor_set, .dstBinding = 2, .descriptorCount = 1,
		  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		  .pBufferInfo = &spot_light_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		  .dstSet = scene_descriptor_set, .dstBinding = 3, .descriptorCount = 1,
		  .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		  .pImageInfo = &shadow_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		  .dstSet = model_descriptor_set, .dstBinding = 0, .descriptorCount = 1,
		  .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		  .pBufferInfo = &model_buffer_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		  .dstSet = model_descriptor_set, .dstBinding = 1, .descriptorCount = 1,
		  .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		  .pImageInfo = &texture_info },
	};
	vkUpdateDescriptorSets(context.device, 6, writes, 0, nullptr);
	return true;
}

bool createVisualizationPipelines() {
	auto& context = graphics::internal::context;
	const VkPushConstantRange push_constants{
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0,
		.size = sizeof(VisualPushConstants),
	};
	const VkPipelineLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_constants,
	};
	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr,
	                           &visual_pipeline_layout) != VK_SUCCESS) {
		return false;
	}

	const VkPipelineShaderStageCreateInfo marker_stages[] = {
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = visual_vertex_shader, .pName = "main" },
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = visual_fragment_shader, .pName = "main" },
	};
	const VkPipelineShaderStageCreateInfo line_stages[] = {
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = line_vertex_shader, .pName = "main" },
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = line_fragment_shader, .pName = "main" },
	};
	const VkVertexInputBindingDescription binding{
		.binding = 0, .stride = sizeof(VisualVertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription attributes[] = {
		{ .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		  .offset = offsetof(VisualVertex, position) },
		{ .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		  .offset = offsetof(VisualVertex, color) },
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = attributes,
	};
	const VkPipelineViewportStateCreateInfo viewport_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1, .scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisample{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth_stencil{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE, .depthWriteEnable = VK_FALSE,
		.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
	};
	const VkPipelineColorBlendAttachmentState blend_attachment{
		.blendEnable = VK_FALSE, .colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
		VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};
	const VkPipelineColorBlendStateCreateInfo color_blend{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1, .pAttachments = &blend_attachment,
	};
	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR
	};
	const VkPipelineDynamicStateCreateInfo dynamic_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2, .pDynamicStates = dynamic_states,
	};
	const VkPipelineInputAssemblyStateCreateInfo marker_assembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkGraphicsPipelineCreateInfo marker_info{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2, .pStages = marker_stages, .pVertexInputState = &vertex_input,
		.pInputAssemblyState = &marker_assembly, .pViewportState = &viewport_state,
		.pRasterizationState = &rasterization, .pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil, .pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state, .layout = visual_pipeline_layout,
		.renderPass = context.render_pass, .subpass = 0,
	};
	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &marker_info,
	                              nullptr, &visual_pipeline) != VK_SUCCESS) {
		return false;
	}
	const VkPipelineInputAssemblyStateCreateInfo line_assembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
	};
	const VkPipelineDepthStencilStateCreateInfo line_depth_stencil{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_FALSE,
		.depthWriteEnable = VK_FALSE,
	};
	const VkGraphicsPipelineCreateInfo line_info{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2, .pStages = line_stages, .pVertexInputState = &vertex_input,
		.pInputAssemblyState = &line_assembly, .pViewportState = &viewport_state,
		.pRasterizationState = &rasterization, .pMultisampleState = &multisample,
		.pDepthStencilState = &line_depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state, .layout = visual_pipeline_layout,
		.renderPass = context.render_pass, .subpass = 0,
	};
	return vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &line_info,
	                                 nullptr, &line_pipeline) == VK_SUCCESS;
}

} // namespace

bool initialize() {
	auto& context = graphics::internal::context;
	const Mesh mesh = createTruncatedTetrahedron();
	const Mesh floor = createFloor();
	index_count = static_cast<uint32_t>(mesh.indices.size());
	floor_index_count = static_cast<uint32_t>(floor.indices.size());
	std::vector<VisualVertex> marker_vertices;
	marker_vertices.reserve(mesh.vertices.size());
	for (const Vertex& vertex : mesh.vertices) {
		marker_vertices.push_back({
			.position = { vertex.position[0], vertex.position[1], vertex.position[2] },
			.color = { 1.0f, 1.0f, 1.0f },
		});
	}

	VkBuffer vertex_staging_buffer = VK_NULL_HANDLE;
	VmaAllocation vertex_staging_allocation = VK_NULL_HANDLE;
	VkBuffer index_staging_buffer = VK_NULL_HANDLE;
	VmaAllocation index_staging_allocation = VK_NULL_HANDLE;
	VkBuffer floor_vertex_staging_buffer = VK_NULL_HANDLE;
	VmaAllocation floor_vertex_staging_allocation = VK_NULL_HANDLE;
	VkBuffer floor_index_staging_buffer = VK_NULL_HANDLE;
	VmaAllocation floor_index_staging_allocation = VK_NULL_HANDLE;
	const VkDeviceSize vertex_size = sizeof(Vertex) * mesh.vertices.size();
	const VkDeviceSize index_size = sizeof(uint16_t) * mesh.indices.size();
	const VkDeviceSize floor_vertex_size = sizeof(Vertex) * floor.vertices.size();
	const VkDeviceSize floor_index_size = sizeof(uint16_t) * floor.indices.size();
	if (!createBuffer(vertex_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                  mesh.vertices.data(), &vertex_staging_allocation, &vertex_staging_buffer) ||
	    !createDeviceBuffer(vertex_size,
	                        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                        &vertex_allocation, &vertex_buffer) ||
	    !copyBuffer(vertex_staging_buffer, vertex_buffer, vertex_size) ||
	    !createBuffer(index_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                  mesh.indices.data(), &index_staging_allocation, &index_staging_buffer) ||
	    !createDeviceBuffer(index_size,
	                        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                        &index_allocation, &index_buffer) ||
	    !copyBuffer(index_staging_buffer, index_buffer, index_size) ||
	    !createBuffer(floor_vertex_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                  floor.vertices.data(), &floor_vertex_staging_allocation,
	                  &floor_vertex_staging_buffer) ||
	    !createDeviceBuffer(floor_vertex_size,
	                        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                        &floor_vertex_allocation, &floor_vertex_buffer) ||
	    !copyBuffer(floor_vertex_staging_buffer, floor_vertex_buffer, floor_vertex_size) ||
	    !createBuffer(floor_index_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                  floor.indices.data(), &floor_index_staging_allocation,
	                  &floor_index_staging_buffer) ||
	    !createDeviceBuffer(floor_index_size,
	                        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                        &floor_index_allocation, &floor_index_buffer) ||
	    !copyBuffer(floor_index_staging_buffer, floor_index_buffer, floor_index_size) ||
	    !createBuffer(sizeof(VisualVertex) * marker_vertices.size(),
	                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, marker_vertices.data(),
	                  &marker_vertex_allocation, &marker_vertex_buffer)) {
		std::cerr << "Failed to create truncated tetrahedron buffers\n";
		shutdown();
		return false;
	}
	vmaDestroyBuffer(context.allocator, vertex_staging_buffer, vertex_staging_allocation);
	vmaDestroyBuffer(context.allocator, index_staging_buffer, index_staging_allocation);
	vmaDestroyBuffer(context.allocator, floor_vertex_staging_buffer, floor_vertex_staging_allocation);
	vmaDestroyBuffer(context.allocator, floor_index_staging_buffer, floor_index_staging_allocation);
	if (!createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr,
	                  &scene_uniform_allocation, &scene_uniform_buffer)) {
		std::cerr << "Failed to create scene uniform buffer\n";
		shutdown();
		return false;
	}
	if (!createBuffer(sizeof(PointLight) * max_point_lights,
	                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr,
	                  &point_light_allocation, &point_light_buffer)) {
		std::cerr << "Failed to create point light storage buffer\n";
		shutdown();
		return false;
	}
	if (!createBuffer(sizeof(SpotLight) * max_spot_lights,
	                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr,
	                  &spot_light_allocation, &spot_light_buffer)) {
		std::cerr << "Failed to create spotlight storage buffer\n";
		shutdown();
		return false;
	}
	if (!point_lights.empty() &&
	    vmaCopyMemoryToAllocation(context.allocator, point_lights.data(),
	                              point_light_allocation, 0,
	                              sizeof(PointLight) * point_lights.size()) != VK_SUCCESS) {
		std::cerr << "Failed to initialize point light storage buffer\n";
		shutdown();
		return false;
	}
	if (!spot_lights.empty() &&
	    vmaCopyMemoryToAllocation(context.allocator, spot_lights.data(),
	                              spot_light_allocation, 0,
	                              sizeof(SpotLight) * spot_lights.size()) != VK_SUCCESS) {
		std::cerr << "Failed to initialize spotlight storage buffer\n";
		shutdown();
		return false;
	}
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const VkDeviceSize alignment =
		properties.limits.minUniformBufferOffsetAlignment;
	model_uniform_stride = (sizeof(ModelUniforms) + alignment - 1) & ~(alignment - 1);
	if (!createBuffer(model_uniform_stride * model_count,
	                  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr,
	                  &model_uniform_allocation, &model_uniform_buffer)) {
		std::cerr << "Failed to create dynamic model uniform buffer\n";
		shutdown();
		return false;
	}

	int texture_width = 0;
	int texture_height = 0;
	int texture_channels = 0;
	stbi_uc* texture_pixels = stbi_load("assets/checkerboard.tga",
	                                    &texture_width,
	                                    &texture_height,
	                                    &texture_channels,
	                                    STBI_rgb_alpha);
	if (texture_pixels == nullptr) {
		std::cerr << "Failed to load assets/checkerboard.tga: "
		          << stbi_failure_reason() << '\n';
		shutdown();
		return false;
	}
	const VkDeviceSize texture_size =
		static_cast<VkDeviceSize>(texture_width * texture_height * 4);
	VkBuffer texture_staging_buffer = VK_NULL_HANDLE;
	VmaAllocation texture_staging_allocation = VK_NULL_HANDLE;
	if (!createBuffer(texture_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                  texture_pixels,
	                  &texture_staging_allocation,
	                  &texture_staging_buffer)) {
		stbi_image_free(texture_pixels);
		shutdown();
		return false;
	}
	stbi_image_free(texture_pixels);

	const VkImageCreateInfo texture_image_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.extent = {
			static_cast<uint32_t>(texture_width),
			static_cast<uint32_t>(texture_height),
			1,
		},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo texture_allocation_info{
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};
	if (vmaCreateImage(context.allocator, &texture_image_info,
	                   &texture_allocation_info, &texture_image,
	                   &texture_image_allocation, nullptr) != VK_SUCCESS) {
		vmaDestroyBuffer(context.allocator, texture_staging_buffer,
		                 texture_staging_allocation);
		shutdown();
		return false;
	}
	if (!transitionAndCopyTexture(texture_staging_buffer, texture_image,
	                              static_cast<uint32_t>(texture_width),
	                              static_cast<uint32_t>(texture_height))) {
		vmaDestroyBuffer(context.allocator, texture_staging_buffer,
		                 texture_staging_allocation);
		shutdown();
		return false;
	}
	vmaDestroyBuffer(context.allocator, texture_staging_buffer,
	                 texture_staging_allocation);

	const VkImageViewCreateInfo texture_view_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	if (vkCreateImageView(context.device, &texture_view_info, nullptr,
	                      &texture_image_view) != VK_SUCCESS) {
		shutdown();
		return false;
	}
	const VkSamplerCreateInfo sampler_info{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.compareEnable = VK_FALSE,
		.compareOp = VK_COMPARE_OP_NEVER,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
		.unnormalizedCoordinates = VK_FALSE,
	};
	if (vkCreateSampler(context.device, &sampler_info, nullptr,
	                    &texture_sampler) != VK_SUCCESS) {
		shutdown();
		return false;
	}
	if (!createShadowResources()) {
		shutdown();
		return false;
	}

	vertex_shader = createShaderModule(readFile("shaders/truncated_tetrahedron.vert.spv"));
	fragment_shader = createShaderModule(readFile("shaders/truncated_tetrahedron.frag.spv"));
	visual_vertex_shader = createShaderModule(readFile("shaders/light_visualization.vert.spv"));
	visual_fragment_shader = createShaderModule(readFile("shaders/light_visualization.frag.spv"));
	line_vertex_shader = createShaderModule(readFile("shaders/light_lines.vert.spv"));
	line_fragment_shader = createShaderModule(readFile("shaders/light_lines.frag.spv"));
	shadow_vertex_shader = createShaderModule(readFile("shaders/shadow.vert.spv"));
	if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE ||
	    visual_vertex_shader == VK_NULL_HANDLE || visual_fragment_shader == VK_NULL_HANDLE ||
	    line_vertex_shader == VK_NULL_HANDLE || line_fragment_shader == VK_NULL_HANDLE ||
	    shadow_vertex_shader == VK_NULL_HANDLE ||
	    !createDescriptorResources()) {
		std::cerr << "Failed to create truncated tetrahedron shader resources\n";
		shutdown();
		return false;
	}

	const VkPipelineLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = static_cast<uint32_t>(descriptor_set_layouts.size()),
		.pSetLayouts = descriptor_set_layouts.data(),
	};
	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr,
	                           &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create truncated tetrahedron pipeline layout\n";
		shutdown();
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vertex_shader, .pName = "main" },
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fragment_shader, .pName = "main" },
	};
	const VkVertexInputBindingDescription binding{
		.binding = 0, .stride = sizeof(Vertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription attribute{
		.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, position),
	};
	const VkVertexInputAttributeDescription normal_attribute{
		.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, normal),
	};
	const VkVertexInputAttributeDescription texcoord_attribute{
		.location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,
		.offset = offsetof(Vertex, tex_coord),
	};
	const VkVertexInputAttributeDescription attributes[] = {
		attribute, normal_attribute, texcoord_attribute
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 3,
		.pVertexAttributeDescriptions = attributes,
	};
	const VkPipelineInputAssemblyStateCreateInfo input_assembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1, .scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisample{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth_stencil{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkPipelineColorBlendAttachmentState blend_attachment{
		.blendEnable = VK_FALSE, .colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
		VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};
	const VkPipelineColorBlendStateCreateInfo color_blend{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1, .pAttachments = &blend_attachment,
	};
	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR
	};
	const VkPipelineDynamicStateCreateInfo dynamic_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2, .pDynamicStates = dynamic_states,
	};
	const VkGraphicsPipelineCreateInfo pipeline_info{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2, .pStages = stages, .pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly, .pViewportState = &viewport_state,
		.pRasterizationState = &rasterization, .pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil, .pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state, .layout = pipeline_layout,
		.renderPass = context.render_pass, .subpass = 0,
	};
	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
	                              nullptr, &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create truncated tetrahedron graphics pipeline\n";
		shutdown();
		return false;
	}
	const VkPipelineShaderStageCreateInfo shadow_stage{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = shadow_vertex_shader,
		.pName = "main",
	};
	const VkVertexInputBindingDescription shadow_binding{
		.binding = 0, .stride = sizeof(Vertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription shadow_attribute{
		.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, position),
	};
	const VkPipelineVertexInputStateCreateInfo shadow_vertex_input{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &shadow_binding,
		.vertexAttributeDescriptionCount = 1,
		.pVertexAttributeDescriptions = &shadow_attribute,
	};
	const VkPipelineInputAssemblyStateCreateInfo shadow_assembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo shadow_viewport_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1, .scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo shadow_rasterization{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = VK_TRUE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo shadow_multisample{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo shadow_depth_stencil{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkDynamicState shadow_dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS
	};
	const VkPipelineDynamicStateCreateInfo shadow_dynamic_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 3,
		.pDynamicStates = shadow_dynamic_states,
	};
	const VkPipelineRenderingCreateInfo shadow_rendering{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = selectShadowFormat(context.physical_device),
	};
	const VkGraphicsPipelineCreateInfo shadow_pipeline_info{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &shadow_rendering,
		.stageCount = 1,
		.pStages = &shadow_stage,
		.pVertexInputState = &shadow_vertex_input,
		.pInputAssemblyState = &shadow_assembly,
		.pViewportState = &shadow_viewport_state,
		.pRasterizationState = &shadow_rasterization,
		.pMultisampleState = &shadow_multisample,
		.pDepthStencilState = &shadow_depth_stencil,
		.pDynamicState = &shadow_dynamic_state,
		.layout = pipeline_layout,
	};
	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                              &shadow_pipeline_info, nullptr,
	                              &shadow_pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow graphics pipeline\n";
		shutdown();
		return false;
	}
	const size_t max_line_vertices =
		2 * max_point_lights +
		(2 + 4 * visualization_cone_segments) * max_spot_lights;
	if (!createBuffer(sizeof(VisualVertex) * max_line_vertices,
	                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, nullptr,
	                  &visual_line_allocation, &visual_line_buffer) ||
	    !createVisualizationPipelines()) {
		std::cerr << "Failed to create light visualization resources\n";
		shutdown();
		return false;
	}
	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	if (context.device != VK_NULL_HANDLE) {
		vkQueueWaitIdle(context.graphics_queue);
		vkDestroyPipeline(context.device, pipeline, nullptr);
		vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		vkDestroyPipeline(context.device, visual_pipeline, nullptr);
		vkDestroyPipeline(context.device, line_pipeline, nullptr);
		vkDestroyPipelineLayout(context.device, visual_pipeline_layout, nullptr);
		vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
		for (VkDescriptorSetLayout layout : descriptor_set_layouts) {
			vkDestroyDescriptorSetLayout(context.device, layout, nullptr);
		}
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		vkDestroyShaderModule(context.device, visual_vertex_shader, nullptr);
		vkDestroyShaderModule(context.device, visual_fragment_shader, nullptr);
		vkDestroyShaderModule(context.device, line_vertex_shader, nullptr);
		vkDestroyShaderModule(context.device, line_fragment_shader, nullptr);
		vkDestroyShaderModule(context.device, shadow_vertex_shader, nullptr);
		vmaDestroyBuffer(context.allocator, scene_uniform_buffer, scene_uniform_allocation);
		vmaDestroyBuffer(context.allocator, model_uniform_buffer, model_uniform_allocation);
		vmaDestroyBuffer(context.allocator, point_light_buffer, point_light_allocation);
		vmaDestroyBuffer(context.allocator, spot_light_buffer, spot_light_allocation);
		vmaDestroyBuffer(context.allocator, visual_line_buffer, visual_line_allocation);
		vkDestroySampler(context.device, texture_sampler, nullptr);
		vkDestroySampler(context.device, shadow_sampler, nullptr);
		vkDestroyImageView(context.device, texture_image_view, nullptr);
		vkDestroyImageView(context.device, shadow_image_view, nullptr);
		vmaDestroyImage(context.allocator, texture_image, texture_image_allocation);
		vmaDestroyImage(context.allocator, shadow_image, shadow_image_allocation);
		vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
		vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);
		vmaDestroyBuffer(context.allocator, marker_vertex_buffer, marker_vertex_allocation);
		vmaDestroyBuffer(context.allocator, floor_index_buffer, floor_index_allocation);
		vmaDestroyBuffer(context.allocator, floor_vertex_buffer, floor_vertex_allocation);
	}
	pipeline = VK_NULL_HANDLE;
	shadow_pipeline = VK_NULL_HANDLE;
	pipeline_layout = VK_NULL_HANDLE;
	visual_pipeline = VK_NULL_HANDLE;
	line_pipeline = VK_NULL_HANDLE;
	visual_pipeline_layout = VK_NULL_HANDLE;
	descriptor_set_layouts = {};
	descriptor_pool = VK_NULL_HANDLE;
	scene_uniform_buffer = VK_NULL_HANDLE;
	scene_uniform_allocation = VK_NULL_HANDLE;
	scene_descriptor_set = VK_NULL_HANDLE;
	model_uniform_buffer = VK_NULL_HANDLE;
	model_uniform_allocation = VK_NULL_HANDLE;
	model_descriptor_set = VK_NULL_HANDLE;
	model_uniform_stride = 0;
	texture_image = VK_NULL_HANDLE;
	texture_image_allocation = VK_NULL_HANDLE;
	texture_image_view = VK_NULL_HANDLE;
	texture_sampler = VK_NULL_HANDLE;
	point_light_buffer = VK_NULL_HANDLE;
	point_light_allocation = VK_NULL_HANDLE;
	spot_light_buffer = VK_NULL_HANDLE;
	spot_light_allocation = VK_NULL_HANDLE;
	vertex_shader = VK_NULL_HANDLE;
	fragment_shader = VK_NULL_HANDLE;
	vertex_buffer = VK_NULL_HANDLE;
	index_buffer = VK_NULL_HANDLE;
	vertex_allocation = VK_NULL_HANDLE;
	index_allocation = VK_NULL_HANDLE;
	marker_vertex_buffer = VK_NULL_HANDLE;
	marker_vertex_allocation = VK_NULL_HANDLE;
	floor_vertex_buffer = VK_NULL_HANDLE;
	floor_index_buffer = VK_NULL_HANDLE;
	floor_vertex_allocation = VK_NULL_HANDLE;
	floor_index_allocation = VK_NULL_HANDLE;
	visual_line_buffer = VK_NULL_HANDLE;
	visual_line_allocation = VK_NULL_HANDLE;
	visual_line_vertex_count = 0;
	shadow_vertex_shader = VK_NULL_HANDLE;
	shadow_image = VK_NULL_HANDLE;
	shadow_image_allocation = VK_NULL_HANDLE;
	shadow_image_view = VK_NULL_HANDLE;
	shadow_sampler = VK_NULL_HANDLE;
	shadow_image_initialized = false;
}

void update(double time) {
	const double delta_time = std::clamp(time - previous_time, 0.0, 0.1);
	previous_time = time;
	if (animation_playing) {
		animation_time += delta_time * static_cast<double>(animation_speed);
	}

	ImGui::Begin("Truncated tetrahedron");
	ImGui::Checkbox("Perspective projection", &perspective_projection);
	ImGui::Separator();
	ImGui::Text("Camera");
	ImGui::DragFloat3("Camera position", camera_position, 0.05f);
	ImGui::DragFloat2("Camera rotation (degrees)", camera_rotation, 1.0f);
	ImGui::SliderFloat("Camera FOV", &camera_fov, 20.0f, 120.0f);
	ImGui::Separator();
	ImGui::Text("Directional light");
	ImGui::DragFloat3("Light direction", light_direction, 0.05f);
	ImGui::ColorEdit3("Light color", light_color);
	ImGui::SliderFloat("Light intensity", &light_intensity, 0.0f, 5.0f);
	ImGui::ColorEdit3("Ambient light", ambient_color);
	ImGui::SliderFloat("Shadow area", &shadow_area, 2.0f, 20.0f);
	ImGui::SliderFloat("Shadow depth bias", &shadow_depth_bias, 0.0f, 0.02f,
	                   "%.5f");
	ImGui::Separator();
	ImGui::Checkbox("Show light visualization", &show_light_visualization);
	ImGui::Text("Point lights: %zu / %zu", point_lights.size(), max_point_lights);
	if (point_lights.size() < max_point_lights && ImGui::Button("Add point light")) {
		point_lights.push_back({
			{ 0.0f, 1.5f, 1.5f, 1.0f },
			{ 1.0f, 1.0f, 1.0f, 6.0f },
		});
	}
	ImGui::SameLine();
	if (point_lights.size() > 0 && ImGui::Button("Remove last point light")) {
		point_lights.pop_back();
	}
	for (size_t i = 0; i < point_lights.size(); ++i) {
		char label[48];
		std::snprintf(label, sizeof(label), "Point light %zu", i + 1);
		if (ImGui::TreeNode(label)) {
			char control[64];
			std::snprintf(control, sizeof(control), "Position##point%zu", i);
			ImGui::DragFloat3(control, point_lights[i].position, 0.05f);
			std::snprintf(control, sizeof(control), "Color##point%zu", i);
			ImGui::ColorEdit3(control, point_lights[i].color_intensity);
			std::snprintf(control, sizeof(control), "Intensity##point%zu", i);
			ImGui::SliderFloat(control, &point_lights[i].color_intensity[3], 0.0f, 50.0f);
			ImGui::TreePop();
		}
	}
	ImGui::Separator();
	ImGui::Text("Spotlights: %zu / %zu", spot_lights.size(), max_spot_lights);
	if (spot_lights.size() < max_spot_lights && ImGui::Button("Add spotlight")) {
		spot_lights.push_back({
			{ 0.0f, 2.0f, 2.0f, 1.0f },
			{ 0.0f, -0.7f, -1.0f, 0.0f },
			{ 1.0f, 1.0f, 1.0f, 12.0f },
			{ 18.0f, 30.0f, 0.0f, 0.0f },
		});
	}
	ImGui::SameLine();
	if (!spot_lights.empty() && ImGui::Button("Remove last spotlight")) {
		spot_lights.pop_back();
	}
	for (size_t i = 0; i < spot_lights.size(); ++i) {
		char label[48];
		std::snprintf(label, sizeof(label), "Spotlight %zu", i + 1);
		if (ImGui::TreeNode(label)) {
			char control[64];
			std::snprintf(control, sizeof(control), "Position##spot%zu", i);
			ImGui::DragFloat3(control, spot_lights[i].position, 0.05f);
			std::snprintf(control, sizeof(control), "Direction##spot%zu", i);
			ImGui::DragFloat3(control, spot_lights[i].direction, 0.05f);
			if (dot({
				spot_lights[i].direction[0],
				spot_lights[i].direction[1],
				spot_lights[i].direction[2],
			}, {
				spot_lights[i].direction[0],
				spot_lights[i].direction[1],
				spot_lights[i].direction[2],
			}) < 0.0001f) {
				spot_lights[i].direction[0] = 0.0f;
				spot_lights[i].direction[1] = -1.0f;
				spot_lights[i].direction[2] = 0.0f;
			}
			std::snprintf(control, sizeof(control), "Color##spot%zu", i);
			ImGui::ColorEdit3(control, spot_lights[i].color_intensity);
			std::snprintf(control, sizeof(control), "Intensity##spot%zu", i);
			ImGui::SliderFloat(control, &spot_lights[i].color_intensity[3], 0.0f, 50.0f);
			std::snprintf(control, sizeof(control), "Inner angle##spot%zu", i);
			ImGui::SliderFloat(control, &spot_lights[i].cone_angles[0],
			                   1.0f, max_spotlight_angle);
			std::snprintf(control, sizeof(control), "Outer angle##spot%zu", i);
			ImGui::SliderFloat(control, &spot_lights[i].cone_angles[1],
			                   1.0f, max_spotlight_angle);
			spot_lights[i].cone_angles[0] =
				std::min(spot_lights[i].cone_angles[0], max_spotlight_angle);
			spot_lights[i].cone_angles[1] =
				std::min(spot_lights[i].cone_angles[1], max_spotlight_angle);
			if (spot_lights[i].cone_angles[1] < spot_lights[i].cone_angles[0]) {
				spot_lights[i].cone_angles[1] = spot_lights[i].cone_angles[0];
			}
			ImGui::TreePop();
		}
	}
	ImGui::Separator();
	ImGui::Text("Objects: %zu (shared dynamic model set)", object_count);
	for (size_t i = 0; i < object_count; ++i) {
		char label[32];
		std::snprintf(label, sizeof(label), "Object %zu", i + 1);
		if (ImGui::TreeNode(label)) {
			char control[64];
			std::snprintf(control, sizeof(control), "Position##%zu", i);
			ImGui::DragFloat3(control, objects[i].position, 0.05f);
			std::snprintf(control, sizeof(control), "Rotation (degrees)##%zu", i);
			ImGui::DragFloat3(control, objects[i].rotation, 1.0f);
			std::snprintf(control, sizeof(control), "Scale##%zu", i);
			ImGui::DragFloat3(control, objects[i].scale, 0.01f, 0.05f, 5.0f);
			std::snprintf(control, sizeof(control), "Color##%zu", i);
			ImGui::ColorEdit3(control, objects[i].color);
			std::snprintf(control, sizeof(control), "Albedo##%zu", i);
			ImGui::ColorEdit3(control, objects[i].albedo);
			std::snprintf(control, sizeof(control), "Specular##%zu", i);
			ImGui::ColorEdit3(control, objects[i].specular);
			std::snprintf(control, sizeof(control), "Shininess##%zu", i);
			ImGui::SliderFloat(control, &objects[i].shininess, 1.0f, 256.0f);
			ImGui::TreePop();
		}
	}
	ImGui::Separator();
	ImGui::Text("Trajectory animation");
	ImGui::Checkbox("Play animation", &animation_playing);
	ImGui::SliderFloat("Speed", &animation_speed, 0.0f, 3.0f);
	ImGui::SliderFloat("Radius", &trajectory_radius, 0.0f, 3.0f);
	ImGui::SliderFloat("Height", &trajectory_height, 0.0f, 2.0f);
	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;
	const float aspect_ratio = static_cast<float>(context.swapchain_extent.width) /
	                           static_cast<float>(context.swapchain_extent.height);
	const float time = static_cast<float>(animation_time);
	const Mat4 projection = perspective_projection
		? perspective(aspect_ratio)
		: orthographic(aspect_ratio);
	const Vec3 eye{ camera_position[0], camera_position[1], camera_position[2] };
	const Vec3 forward = cameraForward();
	const Mat4 view = lookAt(eye, {
		eye.x + forward.x, eye.y + forward.y, eye.z + forward.z
	}, { 0.0f, 1.0f, 0.0f });
	const Mat4 view_projection = multiply(projection, view);
	const Vec3 normalized_light = normalize({
		light_direction[0], light_direction[1], light_direction[2]
	});
	const Vec3 light_position = {
		-normalized_light.x * 12.0f,
		-normalized_light.y * 12.0f,
		-normalized_light.z * 12.0f,
	};
	const Mat4 light_view = lookAt(
		light_position, { 0.0f, -0.5f, 0.0f }, { 0.0f, 1.0f, 0.0f });
	const Mat4 light_view_projection =
		multiply(shadowOrthographic(shadow_area), light_view);
	const SceneUniforms scene_uniforms{
		.view_projection = view_projection,
		.light_view_projection = light_view_projection,
		.camera_position = { eye.x, eye.y, eye.z, 1.0f },
		.light_direction = { normalized_light.x, normalized_light.y,
		                     normalized_light.z, 0.0f },
		.light_color_intensity = { light_color[0], light_color[1],
		                           light_color[2], light_intensity },
		.ambient = { ambient_color[0], ambient_color[1],
		            ambient_color[2], 1.0f },
		.point_light_count = static_cast<uint32_t>(point_lights.size()),
		.spot_light_count = static_cast<uint32_t>(spot_lights.size()),
		.shadow_bias = shadow_depth_bias,
	};
	if (vmaCopyMemoryToAllocation(context.allocator, &scene_uniforms,
	                              scene_uniform_allocation, 0,
	                              sizeof(scene_uniforms)) != VK_SUCCESS) {
		std::cerr << "Failed to update scene uniform buffer\n";
	}
	const VkCommandBufferBeginInfo begin_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);
	const VkImageMemoryBarrier shadow_to_attachment{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = shadow_image_initialized
			? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT)
			: static_cast<VkAccessFlags>(0),
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = shadow_image_initialized
			? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL
			: VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
			.baseMipLevel = 0, .levelCount = 1,
			.baseArrayLayer = 0, .layerCount = 1,
		},
	};
	vkCmdPipelineBarrier(
		fd.command_buffer,
		shadow_image_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
		                          : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
		VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
		0, 0, nullptr, 0, nullptr, 1, &shadow_to_attachment);
	const VkClearValue shadow_clear{ .depthStencil = { 1.0f, 0 } };
	const VkRenderingAttachmentInfo shadow_attachment{
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = shadow_image_view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = shadow_clear,
	};
	const VkRenderingInfo shadow_rendering{
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = { .extent = { shadow_map_size, shadow_map_size } },
		.layerCount = 1,
		.colorAttachmentCount = 0,
		.pDepthAttachment = &shadow_attachment,
	};
	vkCmdBeginRendering(fd.command_buffer, &shadow_rendering);
	const VkViewport shadow_viewport{
		.width = static_cast<float>(shadow_map_size),
		.height = static_cast<float>(shadow_map_size),
		.maxDepth = 1.0f,
	};
	const VkRect2D shadow_scissor{ .extent = { shadow_map_size, shadow_map_size } };
	vkCmdSetViewport(fd.command_buffer, 0, 1, &shadow_viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &shadow_scissor);
	vkCmdSetDepthBias(fd.command_buffer, shadow_depth_bias * 100.0f, 0.0f,
	                  shadow_depth_bias);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
	                  shadow_pipeline);
	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT16);
	const VkDescriptorSet shadow_descriptor_sets[] = {
		scene_descriptor_set, model_descriptor_set
	};
	const auto write_model_uniform = [&](size_t index, const Mat4& model,
	                                     const SceneObject* material) {
		ModelUniforms model_uniforms{ .model = model };
		if (material != nullptr) {
			model_uniforms.material_albedo[0] = material->albedo[0];
			model_uniforms.material_albedo[1] = material->albedo[1];
			model_uniforms.material_albedo[2] = material->albedo[2];
			model_uniforms.material_albedo[3] = 1.0f;
			model_uniforms.material_specular_shininess[0] = material->specular[0];
			model_uniforms.material_specular_shininess[1] = material->specular[1];
			model_uniforms.material_specular_shininess[2] = material->specular[2];
			model_uniforms.material_specular_shininess[3] = material->shininess;
		} else {
			model_uniforms.material_albedo[0] = 0.5f;
			model_uniforms.material_albedo[1] = 0.5f;
			model_uniforms.material_albedo[2] = 0.5f;
			model_uniforms.material_albedo[3] = 1.0f;
			model_uniforms.material_specular_shininess[0] = 0.2f;
			model_uniforms.material_specular_shininess[1] = 0.2f;
			model_uniforms.material_specular_shininess[2] = 0.2f;
			model_uniforms.material_specular_shininess[3] = 16.0f;
		}
		const VkDeviceSize model_offset = index * model_uniform_stride;
		vmaCopyMemoryToAllocation(context.allocator, &model_uniforms,
		                          model_uniform_allocation, model_offset,
		                          sizeof(model_uniforms));
		const uint32_t dynamic_offset = static_cast<uint32_t>(model_offset);
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        pipeline_layout, 0, 2, shadow_descriptor_sets,
		                        1, &dynamic_offset);
		return dynamic_offset;
	};
	for (size_t i = 0; i < object_count; ++i) {
		const float phase = time + static_cast<float>(i) * 2.0943951f;
		const Mat4 trajectory = translation(
			trajectory_radius * std::cos(phase),
			trajectory_height * std::sin(2.0f * phase),
			trajectory_radius * std::sin(phase));
		const Mat4 user_translation = translation(
			objects[i].position[0], objects[i].position[1], objects[i].position[2]);
		const Mat4 rotations = multiply(
			rotation_z(objects[i].rotation[2] * 0.0174532925f),
			multiply(rotation_y(objects[i].rotation[1] * 0.0174532925f),
			         rotation_x(objects[i].rotation[0] * 0.0174532925f)));
		const Mat4 model = multiply(
			user_translation,
			multiply(trajectory, multiply(rotation_y(phase),
				multiply(rotation_x(0.5f * phase),
				        multiply(rotations, scale(objects[i].scale[0],
				                                  objects[i].scale[1],
				                                  objects[i].scale[2]))))));
		write_model_uniform(i, model, &objects[i]);
		vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
	}
	const Mat4 floor_model = identity();
	write_model_uniform(object_count, floor_model, nullptr);
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &floor_vertex_buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, floor_index_buffer, 0, VK_INDEX_TYPE_UINT16);
	vkCmdDrawIndexed(fd.command_buffer, floor_index_count, 1, 0, 0, 0);
	vkCmdEndRendering(fd.command_buffer);
	const VkImageMemoryBarrier shadow_to_read{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
			.baseMipLevel = 0, .levelCount = 1,
			.baseArrayLayer = 0, .layerCount = 1,
		},
	};
	vkCmdPipelineBarrier(fd.command_buffer,
	                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &shadow_to_read);
	shadow_image_initialized = true;
	const VkClearValue clear_values[] = {
		{ .color = {{ 0.03f, 0.04f, 0.07f, 1.0f }} },
		{ .depthStencil = { 1.0f, 0 } },
	};
	const VkRenderPassBeginInfo render_pass_begin{
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass, .framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2, .pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);
	const VkViewport viewport{
		.width = static_cast<float>(context.swapchain_extent.width),
		.height = static_cast<float>(context.swapchain_extent.height),
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor{ .extent = context.swapchain_extent };
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT16);
	if (!point_lights.empty() &&
	    vmaCopyMemoryToAllocation(context.allocator, point_lights.data(),
	                              point_light_allocation, 0,
	                              sizeof(PointLight) * point_lights.size()) != VK_SUCCESS) {
		std::cerr << "Failed to update point light storage buffer\n";
	}
	if (!spot_lights.empty() &&
	    vmaCopyMemoryToAllocation(context.allocator, spot_lights.data(),
	                              spot_light_allocation, 0,
	                              sizeof(SpotLight) * spot_lights.size()) != VK_SUCCESS) {
		std::cerr << "Failed to update spotlight storage buffer\n";
	}
	for (size_t i = 0; i < object_count; ++i) {
		const float phase = time + static_cast<float>(i) * 2.0943951f;
		const Mat4 trajectory = translation(
			trajectory_radius * std::cos(phase),
			trajectory_height * std::sin(2.0f * phase),
			trajectory_radius * std::sin(phase));
		const Mat4 user_translation = translation(
			objects[i].position[0], objects[i].position[1], objects[i].position[2]);
		const Mat4 rotations = multiply(
			rotation_z(objects[i].rotation[2] * 0.0174532925f),
			multiply(rotation_y(objects[i].rotation[1] * 0.0174532925f),
			         rotation_x(objects[i].rotation[0] * 0.0174532925f)));
		const Mat4 animated_rotation = multiply(
			rotation_y(phase), rotation_x(0.5f * phase));
		const Mat4 model = multiply(
			user_translation,
			multiply(trajectory, multiply(animated_rotation, multiply(rotations,
			                              scale(objects[i].scale[0], objects[i].scale[1],
			                                    objects[i].scale[2])))));
		const ModelUniforms model_uniforms{
			.model = model,
			.material_albedo = { objects[i].albedo[0], objects[i].albedo[1],
			                     objects[i].albedo[2], 1.0f },
			.material_specular_shininess = { objects[i].specular[0],
			                                 objects[i].specular[1],
			                                 objects[i].specular[2],
			                                 objects[i].shininess },
		};
		const VkDeviceSize model_offset = i * model_uniform_stride;
		if (vmaCopyMemoryToAllocation(context.allocator, &model_uniforms,
		                              model_uniform_allocation,
		                              model_offset,
		                              sizeof(model_uniforms)) != VK_SUCCESS) {
			std::cerr << "Failed to update dynamic model uniform buffer\n";
			continue;
		}
		const VkDescriptorSet descriptor_sets[] = {
			scene_descriptor_set, model_descriptor_set
		};
		const uint32_t dynamic_offset =
			static_cast<uint32_t>(model_offset);
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        pipeline_layout, 0, 2, descriptor_sets,
		                        1, &dynamic_offset);
		vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
	}
	ModelUniforms floor_uniform{
		.model = identity(),
		.material_albedo = { 0.45f, 0.45f, 0.45f, 1.0f },
		.material_specular_shininess = { 0.15f, 0.15f, 0.15f, 16.0f },
	};
	if (vmaCopyMemoryToAllocation(context.allocator, &floor_uniform,
	                              model_uniform_allocation,
	                              object_count * model_uniform_stride,
	                              sizeof(floor_uniform)) == VK_SUCCESS) {
		const uint32_t floor_dynamic_offset =
			static_cast<uint32_t>(object_count * model_uniform_stride);
		const VkDescriptorSet descriptor_sets[] = {
			scene_descriptor_set, model_descriptor_set
		};
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        pipeline_layout, 0, 2, descriptor_sets,
		                        1, &floor_dynamic_offset);
		vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &floor_vertex_buffer, &offset);
		vkCmdBindIndexBuffer(fd.command_buffer, floor_index_buffer, 0, VK_INDEX_TYPE_UINT16);
		vkCmdDrawIndexed(fd.command_buffer, floor_index_count, 1, 0, 0, 0);
	}
	if (show_light_visualization) {
		std::vector<VisualVertex> line_vertices;
		line_vertices.reserve(
			2 * point_lights.size() +
			(2 * visualization_cone_rings + 1) * 2 * visualization_cone_segments *
				spot_lights.size());
		const auto add_line = [&line_vertices](Vec3 start, Vec3 end,
		                                      const float color[3]) {
			line_vertices.push_back({
				.position = { start.x, start.y, start.z },
				.color = { color[0], color[1], color[2] },
			});
			line_vertices.push_back({
				.position = { end.x, end.y, end.z },
				.color = { color[0], color[1], color[2] },
			});
		};
		for (const PointLight& light : point_lights) {
			add_line(
				{ light.position[0], light.position[1], light.position[2] },
				{ light.position[0], light.position[1], light.position[2] + 0.25f },
				light.color_intensity);
		}
		for (const SpotLight& light : spot_lights) {
			const float white[] = { 1.0f, 1.0f, 1.0f };
			const Vec3 position{ light.position[0], light.position[1], light.position[2] };
			Vec3 direction = normalize({
				light.direction[0], light.direction[1], light.direction[2]
			});
			if (dot(direction, direction) < 0.0001f) {
				direction = { 0.0f, -1.0f, 0.0f };
			}
			Vec3 reference = std::abs(direction.y) < 0.99f
				? Vec3{ 0.0f, 1.0f, 0.0f }
				: Vec3{ 1.0f, 0.0f, 0.0f };
			Vec3 side = normalize(cross(direction, reference));
			if (dot(side, side) < 0.0001f) {
				reference = { 0.0f, 0.0f, 1.0f };
				side = normalize(cross(direction, reference));
			}
			const Vec3 up = normalize(cross(side, direction));
			const float radius = visualization_cone_length *
				std::tan(light.cone_angles[1] * 0.0174532925f);
			std::array<std::array<Vec3, visualization_cone_segments>,
			           visualization_cone_rings + 1> rings{};
			for (size_t ring_index = 0; ring_index <= visualization_cone_rings; ++ring_index) {
				const float distance = visualization_cone_length *
					static_cast<float>(ring_index) /
					static_cast<float>(visualization_cone_rings);
				const float ring_radius = radius *
					static_cast<float>(ring_index) /
					static_cast<float>(visualization_cone_rings);
				for (size_t segment = 0; segment < visualization_cone_segments; ++segment) {
					const float angle = 2.0f * 3.1415926535f *
						static_cast<float>(segment) /
						static_cast<float>(visualization_cone_segments);
					const float side_offset = ring_radius * std::cos(angle);
					const float up_offset = ring_radius * std::sin(angle);
					rings[ring_index][segment] = {
						position.x + direction.x * distance
							+ side.x * side_offset + up.x * up_offset,
						position.y + direction.y * distance
							+ side.y * side_offset + up.y * up_offset,
						position.z + direction.z * distance
							+ side.z * side_offset + up.z * up_offset,
					};
				}
			}
			for (size_t ring_index = 0; ring_index <= visualization_cone_rings; ++ring_index) {
				for (size_t segment = 0; segment < visualization_cone_segments; ++segment) {
					add_line(rings[ring_index][segment],
					         rings[ring_index][(segment + 1) % visualization_cone_segments],
					         white);
				}
			}
			for (size_t ring_index = 0; ring_index < visualization_cone_rings; ++ring_index) {
				for (size_t segment = 0; segment < visualization_cone_segments; ++segment) {
					add_line(rings[ring_index][segment],
					         rings[ring_index + 1][segment],
					         white);
				}
			}
		}
		if (!line_vertices.empty()) {
			visual_line_vertex_count = static_cast<uint32_t>(line_vertices.size());
			if (vmaCopyMemoryToAllocation(context.allocator, line_vertices.data(),
			                              visual_line_allocation, 0,
			                              sizeof(VisualVertex) * line_vertices.size()) != VK_SUCCESS) {
				std::cerr << "Failed to update light visualization line buffer\n";
			}
			vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, line_pipeline);
			vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &visual_line_buffer, &offset);
			const VisualPushConstants line_push{
				.mvp = view_projection,
				.color = { 1.0f, 1.0f, 1.0f, 1.0f },
			};
			vkCmdPushConstants(fd.command_buffer, visual_pipeline_layout,
			                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
			                   0, sizeof(line_push), &line_push);
			vkCmdDraw(fd.command_buffer, visual_line_vertex_count, 1, 0, 0);
		}

		vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, visual_pipeline);
		vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &marker_vertex_buffer, &offset);
		vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT16);
		const auto draw_marker = [&](Vec3 position, const float color[3]) {
			const Mat4 marker_model = multiply(
				translation(position.x, position.y, position.z),
				scale(0.14f, 0.14f, 0.14f));
			const VisualPushConstants push_constants{
				.mvp = multiply(view_projection, marker_model),
				.color = { color[0], color[1], color[2], 1.0f },
			};
			vkCmdPushConstants(fd.command_buffer, visual_pipeline_layout,
			                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
			                   0, sizeof(push_constants), &push_constants);
			vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
		};
		for (const PointLight& light : point_lights) {
			draw_marker({ light.position[0], light.position[1], light.position[2] },
			            light.color_intensity);
		}
		for (const SpotLight& light : spot_lights) {
			draw_marker({ light.position[0], light.position[1], light.position[2] },
			            light.color_intensity);
		}
	}
	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

}

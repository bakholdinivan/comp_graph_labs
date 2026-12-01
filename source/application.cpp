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

#include <imgui.h>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

namespace application {

namespace {

struct Vertex {
	float position[3];
	float color[3];
};

struct Mat4 {
	float value[16]{};
};

struct SceneUniforms {
	Mat4 model_view_projection;
	float base_color[4];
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
	VkBuffer uniform_buffer = VK_NULL_HANDLE;
	VmaAllocation uniform_allocation = VK_NULL_HANDLE;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

constexpr size_t object_count = 3;

VkPipeline pipeline = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkShaderModule vertex_shader = VK_NULL_HANDLE;
VkShaderModule fragment_shader = VK_NULL_HANDLE;
VkBuffer vertex_buffer = VK_NULL_HANDLE;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;
std::array<SceneObject, object_count> objects = {{
	{ { -1.8f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.8f, 0.8f, 0.8f },
	  { 1.0f, 0.25f, 0.2f } },
	{ { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.8f, 0.8f, 0.8f },
	  { 0.2f, 1.0f, 0.35f } },
	{ { 1.8f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.8f, 0.8f, 0.8f },
	  { 0.25f, 0.45f, 1.0f } },
}};
uint32_t index_count = 0;
double animation_time = 0.0;
double previous_time = 0.0;
bool animation_playing = true;
bool perspective_projection = true;
float animation_speed = 1.0f;
float trajectory_radius = 1.0f;
float trajectory_height = 0.5f;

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
	const float f = 1.0f / std::tan(0.5f * 1.04719755f);
	Mat4 result{};
	result.value[0] = f / aspect_ratio;
	result.value[5] = -f;
	result.value[10] = -100.1f / 99.9f;
	result.value[11] = -1.0f;
	result.value[14] = -(2.0f * 0.1f * 100.0f) / 99.9f;
	return result;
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
		mesh.vertices.push_back({
			.position = { point[0] * 0.65f, point[1] * 0.65f, point[2] * 0.65f },
			.color = {
				0.5f + 0.5f * std::abs(point[0]),
				0.5f + 0.5f * std::abs(point[1]),
				0.5f + 0.5f * std::abs(point[2]),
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

bool createDescriptorResources() {
	auto& context = graphics::internal::context;
	const VkDescriptorSetLayoutBinding binding{
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	const VkDescriptorSetLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &binding,
	};
	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
	                                 &descriptor_set_layout) != VK_SUCCESS) {
		return false;
	}

	const VkDescriptorPoolSize pool_size{
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = static_cast<uint32_t>(object_count),
	};
	const VkDescriptorPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = static_cast<uint32_t>(object_count),
		.poolSizeCount = 1,
		.pPoolSizes = &pool_size,
	};
	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
	                           &descriptor_pool) != VK_SUCCESS) {
		return false;
	}
	std::array<VkDescriptorSetLayout, object_count> layouts{};
	layouts.fill(descriptor_set_layout);
	std::array<VkDescriptorSet, object_count> descriptor_sets{};
	const VkDescriptorSetAllocateInfo allocate_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = static_cast<uint32_t>(object_count),
		.pSetLayouts = layouts.data(),
	};
	if (vkAllocateDescriptorSets(context.device, &allocate_info, descriptor_sets.data()) != VK_SUCCESS) {
		return false;
	}
	std::array<VkDescriptorBufferInfo, object_count> buffer_infos{};
	std::array<VkWriteDescriptorSet, object_count> writes{};
	for (size_t i = 0; i < object_count; ++i) {
		objects[i].descriptor_set = descriptor_sets[i];
		buffer_infos[i] = {
			.buffer = objects[i].uniform_buffer,
			.range = sizeof(SceneUniforms),
		};
		writes[i] = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = objects[i].descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &buffer_infos[i],
		};
	}
	vkUpdateDescriptorSets(context.device, static_cast<uint32_t>(object_count),
	                       writes.data(), 0, nullptr);
	return true;
}

} // namespace

bool initialize() {
	auto& context = graphics::internal::context;
	const Mesh mesh = createTruncatedTetrahedron();
	index_count = static_cast<uint32_t>(mesh.indices.size());

	if (!createBuffer(sizeof(Vertex) * mesh.vertices.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                  mesh.vertices.data(), &vertex_allocation, &vertex_buffer) ||
	    !createBuffer(sizeof(uint16_t) * mesh.indices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                  mesh.indices.data(), &index_allocation, &index_buffer)) {
		std::cerr << "Failed to create truncated tetrahedron buffers\n";
		shutdown();
		return false;
	}
	for (SceneObject& object : objects) {
		if (!createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr,
		                  &object.uniform_allocation, &object.uniform_buffer)) {
			std::cerr << "Failed to create object uniform buffer\n";
			shutdown();
			return false;
		}
	}

	vertex_shader = createShaderModule(readFile("shaders/truncated_tetrahedron.vert.spv"));
	fragment_shader = createShaderModule(readFile("shaders/truncated_tetrahedron.frag.spv"));
	if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE ||
	    !createDescriptorResources()) {
		std::cerr << "Failed to create truncated tetrahedron shader resources\n";
		shutdown();
		return false;
	}

	const VkPipelineLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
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
	const VkVertexInputAttributeDescription color_attribute{
		.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, color),
	};
	const VkVertexInputAttributeDescription attributes[] = { attribute, color_attribute };
	const VkPipelineVertexInputStateCreateInfo vertex_input{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 2,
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
	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	if (context.device != VK_NULL_HANDLE) {
		vkQueueWaitIdle(context.graphics_queue);
		vkDestroyPipeline(context.device, pipeline, nullptr);
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
		vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		for (SceneObject& object : objects) {
			vmaDestroyBuffer(context.allocator, object.uniform_buffer,
			                 object.uniform_allocation);
		}
		vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
		vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);
	}
	pipeline = VK_NULL_HANDLE;
	pipeline_layout = VK_NULL_HANDLE;
	descriptor_set_layout = VK_NULL_HANDLE;
	descriptor_pool = VK_NULL_HANDLE;
	vertex_shader = VK_NULL_HANDLE;
	fragment_shader = VK_NULL_HANDLE;
	vertex_buffer = VK_NULL_HANDLE;
	index_buffer = VK_NULL_HANDLE;
	vertex_allocation = VK_NULL_HANDLE;
	index_allocation = VK_NULL_HANDLE;
	for (SceneObject& object : objects) {
		object.uniform_buffer = VK_NULL_HANDLE;
		object.uniform_allocation = VK_NULL_HANDLE;
		object.descriptor_set = VK_NULL_HANDLE;
	}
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
	ImGui::Text("Objects: %zu independent descriptor sets", object_count);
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
	const VkCommandBufferBeginInfo begin_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);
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
	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT16);
	for (size_t i = 0; i < object_count; ++i) {
		const float phase = time + static_cast<float>(i) * 2.0943951f;
		const Mat4 trajectory = translation(
			trajectory_radius * std::cos(phase),
			trajectory_height * std::sin(2.0f * phase),
			trajectory_radius * std::sin(phase));
		const Mat4 user_translation = translation(
			objects[i].position[0], objects[i].position[1], objects[i].position[2] - 5.0f);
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
		const SceneUniforms uniforms{
			.model_view_projection = multiply(projection, model),
			.base_color = { objects[i].color[0], objects[i].color[1],
			                objects[i].color[2], 1.0f },
		};
		if (vmaCopyMemoryToAllocation(context.allocator, &uniforms,
		                              objects[i].uniform_allocation, 0,
		                              sizeof(uniforms)) != VK_SUCCESS) {
			std::cerr << "Failed to update object uniform buffer\n";
			continue;
		}
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        pipeline_layout, 0, 1, &objects[i].descriptor_set,
		                        0, nullptr);
		vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
	}
	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

}

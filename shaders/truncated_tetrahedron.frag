#version 450

layout(set = 0, binding = 0) uniform Transform {
mat4 model_view_projection;
vec4 base_color;
} transform;

layout(location = 0) in vec3 color;
layout(location = 0) out vec4 fragment_color;

void main() {
fragment_color = vec4(color, 1.0) * transform.base_color;
}

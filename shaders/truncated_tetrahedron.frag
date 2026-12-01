#version 450

layout(set = 0, binding = 0) uniform Scene {
mat4 view_projection;
mat4 light_view_projection;
vec4 camera_position;
vec4 light_direction;
vec4 light_color_intensity;
vec4 ambient;
uint point_light_count;
uint spot_light_count;
float shadow_bias;
uint padding[3];
} scene;

struct PointLight {
	vec4 position;
	vec4 color_intensity;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
	PointLight lights[];
} point_lights;

struct SpotLight {
	vec4 position;
	vec4 direction;
	vec4 color_intensity;
	vec4 cone_angles;
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
	SpotLight lights[];
} spot_lights;

layout(set = 0, binding = 3) uniform sampler2DShadow shadow_map;

layout(set = 1, binding = 0) uniform Model {
mat4 model;
vec4 material_albedo;
vec4 material_specular_shininess;
} model_data;

layout(set = 1, binding = 1) uniform sampler2D albedo_texture;

layout(location = 0) in vec3 world_position;
layout(location = 1) in vec3 world_normal;
layout(location = 2) in vec2 uv;
layout(location = 0) out vec4 fragment_color;

void main() {
vec3 n = normalize(world_normal);
vec3 v = normalize(scene.camera_position.xyz - world_position);
vec3 albedo = texture(albedo_texture, uv).rgb *
              model_data.material_albedo.rgb;
vec3 result = scene.ambient.rgb * albedo;

vec4 light_space_position =
	scene.light_view_projection * vec4(world_position, 1.0);
vec3 shadow_coordinates =
	light_space_position.xyz / light_space_position.w;
shadow_coordinates.xy = shadow_coordinates.xy * 0.5 + 0.5;
float shadow_factor = 1.0;
if (shadow_coordinates.x >= 0.0 && shadow_coordinates.x <= 1.0 &&
    shadow_coordinates.y >= 0.0 && shadow_coordinates.y <= 1.0 &&
    shadow_coordinates.z >= 0.0 && shadow_coordinates.z <= 1.0) {
	shadow_factor = texture(
		shadow_map,
		vec3(shadow_coordinates.xy, shadow_coordinates.z - scene.shadow_bias)
	);
}

vec3 directional_light = scene.light_color_intensity.rgb *
                         scene.light_color_intensity.w;
vec3 directional_direction = normalize(-scene.light_direction.xyz);
vec3 directional_halfway = normalize(directional_direction + v);
float directional_diffuse = max(dot(n, directional_direction), 0.0);
float directional_specular = 0.0;
if (directional_diffuse > 0.0) {
	directional_specular = pow(
		max(dot(n, directional_halfway), 0.0),
		model_data.material_specular_shininess.w
	);
}
result += albedo * directional_light * directional_diffuse * shadow_factor;
result += model_data.material_specular_shininess.rgb *
          directional_light * directional_specular * shadow_factor;

for (uint i = 0; i < scene.point_light_count; ++i) {
	vec3 to_light = point_lights.lights[i].position.xyz - world_position;
	float distance_squared = max(dot(to_light, to_light), 0.0001);
	vec3 light_direction = normalize(to_light);
	vec3 halfway = normalize(light_direction + v);
	float diffuse_factor = max(dot(n, light_direction), 0.0);
	float specular_factor = 0.0;
	if (diffuse_factor > 0.0) {
		specular_factor = pow(
			max(dot(n, halfway), 0.0),
			model_data.material_specular_shininess.w
		);
	}
	vec3 light = point_lights.lights[i].color_intensity.rgb *
	             (point_lights.lights[i].color_intensity.w / distance_squared);
	result += albedo * light * diffuse_factor;
	result += model_data.material_specular_shininess.rgb *
	          light * specular_factor;
}

for (uint i = 0; i < scene.spot_light_count; ++i) {
	vec3 from_light = world_position - spot_lights.lights[i].position.xyz;
	float distance_squared = max(dot(from_light, from_light), 0.0001);
	vec3 to_light = normalize(-from_light);
	vec3 halfway = normalize(to_light + v);
	float diffuse_factor = max(dot(n, to_light), 0.0);
	float specular_factor = 0.0;
	if (diffuse_factor > 0.0) {
		specular_factor = pow(
			max(dot(n, halfway), 0.0),
			model_data.material_specular_shininess.w
		);
	}

	vec3 spotlight_direction =
		normalize(spot_lights.lights[i].direction.xyz);
	vec3 from_light_direction = normalize(from_light);
	float cone_cosine = dot(spotlight_direction, from_light_direction);
	float inner_cosine = cos(radians(spot_lights.lights[i].cone_angles.x));
	float outer_cosine = cos(radians(spot_lights.lights[i].cone_angles.y));
	float cone_factor = smoothstep(outer_cosine, inner_cosine, cone_cosine);
	vec3 light = spot_lights.lights[i].color_intensity.rgb *
	             (spot_lights.lights[i].color_intensity.w *
	              cone_factor / distance_squared);
	result += albedo * light * diffuse_factor;
	result += model_data.material_specular_shininess.rgb *
	          light * specular_factor;
}

fragment_color = vec4(result, 1.0);
}

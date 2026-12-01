# Лабораторная работа №3: промежуточный отчёт

## Выполненная базовая часть

Реализована базовая поддержка текстурирования для усечённого тетраэдра:

- загрузка изображения из файловой системы;
- staging-копирование пикселей в GPU `VkImage`;
- переходы layout и `vkCmdCopyBufferToImage`;
- создание `VkImageView` и `VkSampler`;
- процедурные UV-координаты вершин;
- передача UV во fragment shader;
- текстурное альбедо в модели Blinn–Phong;
- vertex/index buffers в device-local памяти через staging buffers;
- один динамический uniform buffer свойств всех объектов;
- общий descriptor set для модели и текстуры.

## Структура вершины

Вместо цвета вершины теперь используется текстурная координата:

```cpp
struct Vertex {
    float position[3];
    float normal[3];
    float tex_coord[2];
};
```

UV генерируются процедурно:

```cpp
.tex_coord = {
    0.5f + 0.5f * point[0],
    0.5f + 0.5f * point[1],
},
```

## Загрузка текстуры

В проект подключён `stb_image`:

```cpp
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
```

Изображение загружается из `assets/checkerboard.tga`:

```cpp
stbi_uc* texture_pixels = stbi_load(
    "assets/checkerboard.tga",
    &texture_width,
    &texture_height,
    &texture_channels,
    STBI_rgb_alpha
);
```

После загрузки пиксели приводятся к RGBA и копируются в `VkImage` формата `VK_FORMAT_R8G8B8A8_SRGB`.

## Копирование текстуры

Пиксели сначала помещаются в staging buffer:

```cpp
createBuffer(
    texture_size,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    texture_pixels,
    &texture_staging_allocation,
    &texture_staging_buffer
);
```

Затем выполняются layout transitions:

```text
UNDEFINED
  -> TRANSFER_DST_OPTIMAL
  -> SHADER_READ_ONLY_OPTIMAL
```

Между переходами выполняется:

```cpp
vkCmdCopyBufferToImage(
    command_buffer,
    staging_buffer,
    image,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    1,
    &copy_region
);
```

## Вершины и индексы в VRAM

Для vertex/index данных используется staging-копирование:

1. staging buffer с `VK_BUFFER_USAGE_TRANSFER_SRC_BIT`;
2. device buffer с `VK_BUFFER_USAGE_TRANSFER_DST_BIT`;
3. дополнительный usage `VK_BUFFER_USAGE_VERTEX_BUFFER_BIT` или `VK_BUFFER_USAGE_INDEX_BUFFER_BIT`;
4. копирование через `vkCmdCopyBuffer`;
5. уничтожение staging buffer после выполнения команды.

Это переводит основные данные модели в device-local память.

## Dynamic model uniform buffer

Вместо отдельного uniform buffer на каждый объект используется один массив свойств моделей:

```cpp
VkBuffer model_uniform_buffer;
VmaAllocation model_uniform_allocation;
VkDescriptorSet model_descriptor_set;
VkDeviceSize model_uniform_stride;
```

Размер элемента выравнивается по `minUniformBufferOffsetAlignment`:

```cpp
model_uniform_stride =
    (sizeof(ModelUniforms) + alignment - 1) & ~(alignment - 1);
```

Буфер создаётся для всех объектов сразу:

```cpp
createBuffer(
    model_uniform_stride * object_count,
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
    nullptr,
    &model_uniform_allocation,
    &model_uniform_buffer
);
```

Перед отрисовкой передается offset конкретного объекта:

```cpp
const VkDeviceSize model_offset = i * model_uniform_stride;
const uint32_t dynamic_offset =
    static_cast<uint32_t>(model_offset);

vkCmdBindDescriptorSets(
    fd.command_buffer,
    VK_PIPELINE_BIND_POINT_GRAPHICS,
    pipeline_layout,
    0,
    2,
    descriptor_sets,
    1,
    &dynamic_offset
);
```

## Descriptor layout

```text
set = 0
  binding 0 — SceneUniforms
  binding 1 — PointLights storage buffer
  binding 2 — SpotLights storage buffer

set = 1
  binding 0 — динамический ModelUniforms
  binding 1 — combined image sampler
```

Для binding модели используется:

```cpp
VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
```

Для текстуры используется:

```cpp
VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
```

Один model descriptor set используется для всех объектов.

## Vertex shader

Vertex shader принимает UV:

```glsl
layout(location = 1) in vec3 vertex_normal;
layout(location = 2) in vec2 tex_coord;
layout(location = 2) out vec2 uv;
```

Передача во fragment shader:

```glsl
uv = tex_coord;
```

Мировая позиция и нормаль продолжают передаваться для освещения.

## Fragment shader

Добавлены bindings:

```glsl
layout(set = 1, binding = 1)
uniform sampler2D albedo_texture;

layout(location = 2) in vec2 uv;
```

Альбедо теперь берётся из текстуры:

```glsl
vec3 albedo = texture(albedo_texture, uv).rgb *
              model_data.material_albedo.rgb;
```

Это альбедо используется во всех расчётах ambient и Blinn–Phong.

## Sampler

Создан sampler с линейной фильтрацией:

```cpp
.magFilter = VK_FILTER_LINEAR,
.minFilter = VK_FILTER_LINEAR,
.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
```

## Проверка

Выполнены:

```text
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build-debug --parallel
glslc truncated_tetrahedron.vert
glslc truncated_tetrahedron.frag
git diff --check
timeout 8s ./build-debug/vulkan-starter-app
```

Результат:

- конфигурация и сборка успешны;
- основные shaders компилируются;
- smoke-тест запускается без падения;
- приложение ожидаемо остановлено командой `timeout`;
- `git diff --check` ошибок не обнаружил.

## Не реализовано в базовой части

Пока отсутствуют:

- выбор нескольких текстур;
- отдельные descriptor sets текстур;
- нетривиальное sampling;
- анимация UV от времени;
- push constants режима sampling;
- specular texture;
- emissive texture;
- резервная чёрная texture.

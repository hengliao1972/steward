#include "sapien_batch_pbr_shade_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace optiling {
static bool HasStorage(gert::TilingContext* context, size_t index, int64_t required)
{
    const auto* input = context->GetInputShape(index);
    if (input == nullptr) return false;
    const auto& shape = input->GetStorageShape();
    int64_t elements = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0 || (dim != 0 && elements > INT64_MAX / dim)) return false;
        elements *= dim;
    }
    return elements >= required;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) return ge::GRAPH_FAILED;
    int64_t values[19];
    for (size_t i = 0; i < 19; ++i) {
        const auto* attr = attrs->GetAttrPointer<int64_t>(i);
        if (attr == nullptr) return ge::GRAPH_FAILED;
        values[i] = *attr;
    }
    const int64_t pixels = values[0];
    const int64_t width = values[1];
    const int64_t height = values[2];
    const int64_t pixel_pitch = values[3];
    const int64_t blocks = values[4];
    const int64_t vertex_count = values[5];
    const int64_t triangle_count = values[6];
    const int64_t entity_count = values[7];
    const int64_t ntex = values[8];
    const int64_t max_levels = values[9];
    const int64_t atlas_texels = values[10];
    const int64_t rgb_pitch = values[11];
    const int64_t views = values[12];
    const int64_t num_lights = values[13];
    const int64_t feature_flags = values[14];
    const int64_t shadow_size = values[15];
    const int64_t shadow_light_idx = values[16];

    for (size_t i = 0; i < 17; ++i) {
        if (i != 10 && (values[i] < INT32_MIN || values[i] > INT32_MAX)) return ge::GRAPH_FAILED;
    }
    if (views < 1 || width <= 0 || height <= 0 || pixels != width * height ||
        pixel_pitch < pixels || blocks < (pixels + 63) / 64 || rgb_pitch < 3 * pixels ||
        vertex_count < 0 || triangle_count < 0 || entity_count < 0 || ntex < 0 ||
        max_levels < 1 || ntex * max_levels > INT32_MAX || atlas_texels < 0 ||
        atlas_texels > INT64_MAX / 16 || num_lights < 0 || feature_flags < 0 || feature_flags > 255 ||
        ((feature_flags & 128) && ((feature_flags & 254) != 224 || shadow_size != 0)) ||
        shadow_size < 0 || shadow_size > INT32_MAX / 4 || shadow_light_idx < -1 ||
        views * blocks > INT64_MAX / 32) {
        return ge::GRAPH_FAILED;
    }

    const int64_t active_lights = std::min<int64_t>(num_lights, 16);
    const bool shadows = shadow_size >= 3 && shadow_light_idx >= 0 && shadow_light_idx < active_lights;
    const int64_t required[] = {
        views * pixel_pitch, views * pixel_pitch, vertex_count * 4,
        triangle_count * 24, triangle_count * 8, (feature_flags & 16) ? triangle_count : 0,
        atlas_texels * 4, ntex * max_levels * 4, entity_count * 16,
        views * 16, views * 8, active_lights * ((feature_flags & 32) ? 24 : 8), 4,
        shadows ? shadow_size * shadow_size : 0, shadows ? 16 : 0,
    };
    for (size_t i = 0; i < sizeof(required) / sizeof(required[0]); ++i) {
        if (!HasStorage(context, i, required[i])) return ge::GRAPH_FAILED;
    }

    if (values[17] < 0 || values[17] > UINT32_MAX || values[18] < 0 || values[18] > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t shadow_bias_bits = static_cast<uint32_t>(values[17]);
    const uint32_t shadow_strength_bits = static_cast<uint32_t>(values[18]);
    float shadow_bias, shadow_strength;
    std::memcpy(&shadow_bias, &shadow_bias_bits, sizeof(float));
    std::memcpy(&shadow_strength, &shadow_strength_bits, sizeof(float));
    if (!std::isfinite(shadow_bias) || !std::isfinite(shadow_strength)) return ge::GRAPH_FAILED;

    SapienBatchPbrShadeTilingData tiling;
    tiling.set_pixels(static_cast<int32_t>(pixels));
    tiling.set_width(static_cast<int32_t>(width));
    tiling.set_height(static_cast<int32_t>(height));
    tiling.set_pixel_pitch(static_cast<int32_t>(pixel_pitch));
    tiling.set_blocks(static_cast<int32_t>(blocks));
    tiling.set_vertex_count(static_cast<int32_t>(vertex_count));
    tiling.set_triangle_count(static_cast<int32_t>(triangle_count));
    tiling.set_entity_count(static_cast<int32_t>(entity_count));
    tiling.set_ntex(static_cast<int32_t>(ntex));
    tiling.set_max_levels(static_cast<int32_t>(max_levels));
    tiling.set_atlas_texels(atlas_texels);
    tiling.set_rgb_pitch(static_cast<int32_t>(rgb_pitch));
    tiling.set_views(static_cast<int32_t>(views));
    tiling.set_num_lights(static_cast<int32_t>(num_lights));
    tiling.set_feature_flags(static_cast<int32_t>(feature_flags));
    tiling.set_shadow_size(static_cast<int32_t>(shadow_size));
    tiling.set_shadow_light_idx(static_cast<int32_t>(shadow_light_idx));
    tiling.set_shadow_bias(shadow_bias);
    tiling.set_shadow_strength(shadow_strength);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) return ge::GRAPH_FAILED;
    const uint32_t dim = (coreNum < 40u) ? coreNum : 40u;
    context->SetBlockDim(dim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t userWorkspaceSize = 0;
    size_t sysWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = userWorkspaceSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) return GRAPH_FAILED;
    const auto* pixel_pitch_attr = attrs->GetAttrPointer<int64_t>(3);
    const auto* blocks_attr = attrs->GetAttrPointer<int64_t>(4);
    const auto* rgb_pitch_attr = attrs->GetAttrPointer<int64_t>(11);
    const auto* views_attr = attrs->GetAttrPointer<int64_t>(12);
    for (const auto* attr : {pixel_pitch_attr, blocks_attr, rgb_pitch_attr, views_attr}) {
        if (attr == nullptr || *attr < 1 || *attr > INT32_MAX) return GRAPH_FAILED;
    }
    const int64_t pixel_pitch = *pixel_pitch_attr;
    const int64_t blocks = *blocks_attr;
    const int64_t rgb_pitch = *rgb_pitch_attr;
    const int64_t views = *views_attr;
    if (views * blocks > INT64_MAX / 32) return GRAPH_FAILED;

    gert::Shape* rgb_shape = context->GetOutputShape(0);
    rgb_shape->SetDimNum(0);
    rgb_shape->AppendDim(views);
    rgb_shape->AppendDim(rgb_pitch);

    gert::Shape* depth_out_shape = context->GetOutputShape(1);
    depth_out_shape->SetDimNum(0);
    depth_out_shape->AppendDim(views);
    depth_out_shape->AppendDim(pixel_pitch);

    gert::Shape* shade_status_shape = context->GetOutputShape(2);
    shade_status_shape->SetDimNum(0);
    shade_status_shape->AppendDim(views);
    shade_status_shape->AppendDim(blocks);
    shade_status_shape->AppendDim(8);

    gert::Shape* sample_status_shape = context->GetOutputShape(3);
    sample_status_shape->SetDimNum(0);
    sample_status_shape->AppendDim(views);
    sample_status_shape->AppendDim(blocks);
    sample_status_shape->AppendDim(8);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_UINT8);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_INT32);
    context->SetOutputDataType(3, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class SapienBatchPbrShade : public OpDef {
public:
    explicit SapienBatchPbrShade(const char* name) : OpDef(name)
    {
        this->Input("triangles")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("depth_in")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v4")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mat_f")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("tri_meta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("te")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("buf4")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mip_meta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("poses")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("world_from_camera")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cameras")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("lights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("ambient")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("shadow_map")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("light_vp")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("rgb")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("depth_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("shade_status")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("sample_status")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("pixels").AttrType(REQUIRED).Int(0);
        this->Attr("width").AttrType(REQUIRED).Int(0);
        this->Attr("height").AttrType(REQUIRED).Int(0);
        this->Attr("pixel_pitch").AttrType(REQUIRED).Int(0);
        this->Attr("blocks").AttrType(REQUIRED).Int(0);
        this->Attr("vertex_count").AttrType(REQUIRED).Int(0);
        this->Attr("triangle_count").AttrType(REQUIRED).Int(0);
        this->Attr("entity_count").AttrType(REQUIRED).Int(0);
        this->Attr("ntex").AttrType(REQUIRED).Int(0);
        this->Attr("max_levels").AttrType(REQUIRED).Int(0);
        this->Attr("atlas_texels").AttrType(REQUIRED).Int(0);
        this->Attr("rgb_pitch").AttrType(REQUIRED).Int(0);
        this->Attr("views").AttrType(REQUIRED).Int(0);
        this->Attr("num_lights").AttrType(REQUIRED).Int(0);
        this->Attr("feature_flags").AttrType(REQUIRED).Int(0);
        this->Attr("shadow_size").AttrType(REQUIRED).Int(0);
        this->Attr("shadow_light_idx").AttrType(REQUIRED).Int(0);
        this->Attr("shadow_bias_bits").AttrType(REQUIRED).Int(0);
        this->Attr("shadow_strength_bits").AttrType(REQUIRED).Int(0);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        OpAICoreConfig aicoreConfig;
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

OP_ADD(SapienBatchPbrShade);
}

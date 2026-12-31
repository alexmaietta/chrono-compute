// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverGraph.h"

#include <optional>
#include <string_view>
#include <utility>

#include "DriverGraphKernels.h"

namespace chrono_compute {

namespace {

constexpr int relaxed_capture = 2;

struct CapturePoint {
    void* graph = nullptr;
    void* const* nodes = nullptr;
    const void* edges = nullptr;
    size_t node_count = 0;
};

CapturePoint FindCapturePoint(const DriverContext& context, void* stream)
{
    int status = 0;
    unsigned long long id = 0;
    CapturePoint point;
    context.Call(
        context.GetApi().dynamic_graphs->get_capture,
        stream,
        &status,
        &id,
        &point.graph,
        &point.nodes,
        &point.edges,
        &point.node_count
    );
    return point;
}

struct ConditionalNodeDesc {
    int type;
    int reserved_head[3];
    unsigned long long condition;
    int kind;
    unsigned body_count;
    void** bodies;
    void* context;
    long long reserved_middle[25];
    long long reserved_tail;
};

static_assert(sizeof(ConditionalNodeDesc) == 256, "CUgraphNodeParams has 256 bytes");

struct UpdatableAttribute {
    int id;
    int reserved_head;
    int is_updatable;
    int reserved_middle;
    void* node;
    long long reserved_tail[6];
};

static_assert(sizeof(UpdatableAttribute) == 72, "CUlaunchAttribute has 72 bytes");

struct ConfiguredLaunchDesc {
    std::array<unsigned, 3> group_count;
    std::array<unsigned, 3> block_shape;
    unsigned shared_memory;
    void* stream;
    UpdatableAttribute* attributes;
    unsigned attribute_count;
};

static_assert(sizeof(ConfiguredLaunchDesc) == 56, "CUlaunchConfig has 56 bytes");

struct NodeLaunchDesc {
    void* function;
    std::array<unsigned, 3> group_count;
    std::array<unsigned, 3> block_shape;
    unsigned shared_memory;
    void** parameters;
    void** packed_parameters;
    void* kernel;
    void* context;
};

static_assert(sizeof(NodeLaunchDesc) == 72, "CUDA_KERNEL_NODE_PARAMS has 72 bytes");

constexpr const char* condition_setter = "SetGraphCondition";
constexpr const char* group_count_setter = "SetGroupCount";

}  // namespace

DriverGraphSetters::DriverGraphSetters(std::shared_ptr<const DriverContext> context)
    : m_context(std::move(context))
{
}

void* DriverGraphSetters::Load(const char* name)
{
    const std::string_view source = driver_graph_kernels[0];
    KernelCode code = {};
    code.name = name;
    code.cuda_source = source.data();
    code.cuda_size = source.size();

    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_modules.try_emplace(name, m_context, code).first->second.FindFunction(name);
}

DriverGraph::DriverGraph(std::shared_ptr<const DriverContext> context, void* recorded)
    : m_context(std::move(context)),
      m_recorded(recorded, [&driver = *m_context](void* graph) {
          driver.CallOrWarn(driver.GetApi().destroy_graph, graph);
      })
{
    constexpr unsigned long long no_flags = 0;
    void* instance = nullptr;
    m_context->Call(m_context->GetApi().instantiate_graph, &instance, recorded, no_flags);
    m_instance = std::shared_ptr<void>(instance, [&driver = *m_context](void* graph) {
        driver.CallOrWarn(driver.GetApi().destroy_graph_instance, graph);
    });
}

void DriverGraph::Upload(void* stream)
{
    const std::optional<DriverDynamicGraphApi>& api = m_context->GetApi().dynamic_graphs;
    if (api)
        m_context->Call(api->upload_graph, m_instance.get(), stream);
}

void DriverGraph::Launch(void* stream)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_context->Call(m_context->GetApi().launch_graph, m_instance.get(), stream);
}

DriverGraphCapture::DriverGraphCapture(
    std::shared_ptr<const DriverContext> context,
    DriverGraphSetters& setters
)
    : m_context(std::move(context)),
      m_setters(setters),
      m_stream(m_context->CreateStream(0)),
      m_body_stream(m_context->CreateStream(0))
{
    m_context->Call(m_context->GetApi().begin_capture, m_stream.get(), relaxed_capture);
    m_is_open = true;
}

DriverGraphCapture::~DriverGraphCapture()
{
    if (!m_is_open)
        return;

    const DriverApi& api = m_context->GetApi();
    void* graph = nullptr;
    if (m_is_in_body)
        m_context->CallOrWarn(api.end_capture, m_body_stream.get(), &graph);

    graph = nullptr;
    m_context->CallOrWarn(api.end_capture, m_stream.get(), &graph);
    if (graph)
        m_context->CallOrWarn(api.destroy_graph, graph);
}

void* DriverGraphCapture::GetStream() const
{
    return m_is_in_body ? m_body_stream.get() : m_stream.get();
}

void DriverGraphCapture::BeginCondition(uint64_t predicate)
{
    constexpr size_t no_nodes = 0;
    uint64_t condition = CreateCondition();
    void* parameters[] = {&condition, &predicate};
    LaunchSetter(condition_setter, parameters);

    void* const body = AddConditionalNode(condition);
    m_context->Call(
        m_context->GetApi().dynamic_graphs->begin_body,
        m_body_stream.get(),
        body,
        nullptr,
        nullptr,
        no_nodes,
        relaxed_capture
    );
    m_is_in_body = true;
}

void DriverGraphCapture::EndCondition()
{
    m_is_in_body = false;
    void* body = nullptr;
    m_context->Call(m_context->GetApi().end_capture, m_body_stream.get(), &body);
}

void DriverGraphCapture::LaunchIndirect(
    const DriverKernel& kernel,
    const std::array<uint32_t, 3>& largest_group_count,
    uint64_t group_count,
    void** parameters
)
{
    constexpr int updatable_attribute = 13;
    constexpr std::array<unsigned, 3> once = {1, 1, 1};
    const DriverDynamicGraphApi& api = *m_context->GetApi().dynamic_graphs;

    void* updatable_node = nullptr;
    void* setter_parameters[] = {&updatable_node, &group_count};
    LaunchSetter(group_count_setter, setter_parameters);
    void* const setter_node = FindCapturePoint(*m_context, GetStream()).nodes[0];

    UpdatableAttribute attribute = {};
    attribute.id = updatable_attribute;
    attribute.is_updatable = 1;
    ConfiguredLaunchDesc launch = {};
    launch.group_count = largest_group_count;
    launch.block_shape = kernel.GetBlockShape();
    launch.stream = GetStream();
    launch.attributes = &attribute;
    launch.attribute_count = 1;
    void** const packed_parameters = nullptr;
    m_context->Call(
        api.launch_configured,
        static_cast<const void*>(&launch),
        kernel.GetFunction(),
        parameters,
        packed_parameters
    );

    updatable_node = attribute.node;
    NodeLaunchDesc setter = {};
    setter.function = m_setters.Load(group_count_setter);
    setter.group_count = once;
    setter.block_shape = once;
    setter.parameters = setter_parameters;
    m_context->Call(api.set_launch, setter_node, static_cast<const void*>(&setter));
}

std::unique_ptr<DriverGraph> DriverGraphCapture::End()
{
    m_is_open = false;
    void* graph = nullptr;
    m_context->Call(m_context->GetApi().end_capture, m_stream.get(), &graph);
    return std::make_unique<DriverGraph>(m_context, graph);
}

void DriverGraphCapture::LaunchSetter(const char* name, void** parameters)
{
    constexpr unsigned once = 1;
    constexpr unsigned shared_memory = 0;
    void** const packed_parameters = nullptr;
    m_context->Call(
        m_context->GetApi().launch_kernel,
        m_setters.Load(name),
        once,
        once,
        once,
        once,
        once,
        once,
        shared_memory,
        GetStream(),
        parameters,
        packed_parameters
    );
}

uint64_t DriverGraphCapture::CreateCondition() const
{
    constexpr unsigned initially_false = 0;
    constexpr unsigned no_flags = 0;
    const CapturePoint point = FindCapturePoint(*m_context, m_stream.get());

    unsigned long long condition = 0;
    m_context->Call(
        m_context->GetApi().dynamic_graphs->create_handle,
        &condition,
        point.graph,
        m_context->GetHandle(),
        initially_false,
        no_flags
    );
    return condition;
}

void* DriverGraphCapture::AddConditionalNode(uint64_t condition) const
{
    constexpr int conditional_type = 13;
    constexpr int if_kind = 0;
    constexpr unsigned replaces_dependencies = 1;
    constexpr size_t node_count = 1;
    const DriverDynamicGraphApi& api = *m_context->GetApi().dynamic_graphs;

    ConditionalNodeDesc desc = {};
    desc.type = conditional_type;
    desc.condition = condition;
    desc.kind = if_kind;
    desc.body_count = 1;
    desc.context = m_context->GetHandle();

    void* node = nullptr;
    const CapturePoint point = FindCapturePoint(*m_context, m_stream.get());
    m_context->Call(
        api.add_node,
        &node,
        point.graph,
        point.nodes,
        point.edges,
        point.node_count,
        static_cast<void*>(&desc)
    );
    m_context->Call(
        api.set_nodes, m_stream.get(), &node, nullptr, node_count, replaces_dependencies
    );
    return desc.bodies[0];
}

}  // namespace chrono_compute

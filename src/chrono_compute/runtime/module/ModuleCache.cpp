// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/module/ModuleCache.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/core/BuildInfo.h"
#include "chrono_compute/runtime/core/ContentHash.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/File.h"
#include "chrono_compute/runtime/core/KernelCache.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/core/Stopwatch.h"
#include "chrono_compute/runtime/module/KernelHeaderList.h"

namespace chrono_compute {

namespace {

using EntryMagic = std::array<char, 8>;

constexpr EntryMagic entry_magic = {'C', 'C', 'M', 'O', 'D', 'U', 'L', 'E'};
constexpr uint32_t entry_format = 17;

class CorruptEntryError : public Error {
  public:
    using Error::Error;
};

class EntryWriter {
  public:
    template <typename T>
    void Write(const T& value)
    {
        static_assert(std::is_trivially_copyable_v<T>, "Entries store values as bytes");
        m_bytes.append(reinterpret_cast<const char*>(&value), sizeof(T));
    }

    void WriteText(const std::string& text)
    {
        Write<uint64_t>(text.size());
        m_bytes.append(text);
    }

    const std::string& GetBytes() const
    {
        return m_bytes;
    }

  private:
    std::string m_bytes;
};

class EntryReader {
  public:
    explicit EntryReader(std::string bytes)
        : m_bytes(std::move(bytes))
    {
    }

    template <typename T>
    T Read()
    {
        static_assert(std::is_trivially_copyable_v<T>, "Entries store values as bytes");
        Require(sizeof(T));
        T value;
        std::memcpy(&value, m_bytes.data() + m_offset, sizeof(T));
        m_offset += sizeof(T);
        return value;
    }

    std::string ReadText()
    {
        const uint64_t size = Read<uint64_t>();
        Require(size);
        std::string text = m_bytes.substr(m_offset, size);
        m_offset += size;
        return text;
    }

    void RequireEnd() const
    {
        if (m_offset != m_bytes.size())
            throw CorruptEntryError("The cached module has trailing bytes");
    }

  private:
    void Require(uint64_t size) const
    {
        if (m_bytes.size() - m_offset < size)
            throw CorruptEntryError("The cached module is truncated");
    }

    std::string m_bytes;
    size_t m_offset = 0;
};

std::optional<uint64_t> HashFile(const std::filesystem::path& path)
{
    const std::optional<std::string> text = ReadFile(path);
    if (!text)
        return std::nullopt;

    ContentHash hash;
    hash.Append(*text);
    return hash.GetValue();
}

struct Dependency {
    std::filesystem::path path;
    uint64_t hash;
};

bool WriteDependencies(EntryWriter& writer, const std::vector<std::filesystem::path>& dependencies)
{
    writer.Write<uint64_t>(dependencies.size());
    for (const std::filesystem::path& dependency : dependencies)
    {
        const std::optional<uint64_t> hash = HashFile(dependency);
        if (!hash)
            return false;

        writer.WriteText(dependency.u8string());
        writer.Write(*hash);
    }
    return true;
}

std::vector<Dependency> ReadDependencies(EntryReader& reader)
{
    std::vector<Dependency> dependencies(reader.Read<uint64_t>());
    for (Dependency& dependency : dependencies)
    {
        dependency.path = std::filesystem::u8path(reader.ReadText());
        dependency.hash = reader.Read<uint64_t>();
    }
    return dependencies;
}

bool AreUnchanged(const std::vector<Dependency>& dependencies)
{
    return std::all_of(dependencies.begin(), dependencies.end(), [](const Dependency& dependency) {
        return HashFile(dependency.path) == dependency.hash;
    });
}

void WriteElement(EntryWriter& writer, const DataType& dtype)
{
    writer.Write(dtype.scalar_type);
    writer.Write(dtype.kind);
    writer.Write(dtype.rows);
    writer.Write(dtype.columns);
}

DataType ReadElement(EntryReader& reader)
{
    DataType dtype = {};
    dtype.scalar_type = reader.Read<ScalarType>();
    dtype.kind = reader.Read<ElementKind>();
    dtype.rows = reader.Read<int32_t>();
    dtype.columns = reader.Read<int32_t>();
    return dtype;
}

void WriteMetal(EntryWriter& writer, const MetalProgram& metal)
{
    writer.WriteText(metal.source);
    writer.Write(metal.parameter_slot);

    writer.Write<uint64_t>(metal.parameter_moves.size());
    for (const ParameterMove& move : metal.parameter_moves)
        writer.Write(move);
}

MetalProgram ReadMetal(EntryReader& reader)
{
    MetalProgram metal;
    metal.source = reader.ReadText();
    metal.parameter_slot = reader.Read<uint32_t>();

    metal.parameter_moves.resize(reader.Read<uint64_t>());
    for (ParameterMove& move : metal.parameter_moves)
        move = reader.Read<ParameterMove>();
    return metal;
}

void WriteKernel(EntryWriter& writer, const CompiledKernel& kernel)
{
    writer.WriteText(kernel.name);
    writer.Write(kernel.block_shape);
    writer.Write<uint64_t>(kernel.parameter_size);
    writer.Write(kernel.hash);
    writer.Write(kernel.max_registers);

    writer.Write<uint64_t>(kernel.parameters.size());
    for (const CompiledParameter& parameter : kernel.parameters)
    {
        const ParameterType& type = parameter.signature.type;
        writer.WriteText(parameter.signature.name);
        writer.Write(type.kind);
        WriteElement(writer, type.dtype);
        writer.Write(type.ndim);
        writer.Write(type.encoding);
        writer.Write<uint64_t>(parameter.signature.offset);
        writer.WriteText(parameter.cpp_type);
        writer.WriteText(parameter.element_struct);
    }

    writer.Write(kernel.is_differentiable);
    writer.Write<uint64_t>(kernel.entry_parameters.size());
    for (const EntryParameter& parameter : kernel.entry_parameters)
    {
        writer.WriteText(parameter.name);
        writer.WriteText(parameter.slang_type);
        writer.WriteText(parameter.semantic);
    }
    writer.Write(kernel.uses_reports);
    WriteMetal(writer, kernel.metal);
}

CompiledKernel ReadKernel(EntryReader& reader)
{
    CompiledKernel kernel = {};
    kernel.name = reader.ReadText();
    kernel.block_shape = reader.Read<std::array<uint32_t, 3>>();
    kernel.parameter_size = reader.Read<uint64_t>();
    kernel.hash = reader.Read<uint64_t>();
    kernel.max_registers = reader.Read<uint32_t>();

    kernel.parameters.resize(reader.Read<uint64_t>());
    for (CompiledParameter& parameter : kernel.parameters)
    {
        ParameterType& type = parameter.signature.type;
        parameter.signature.name = reader.ReadText();
        type.kind = reader.Read<ParameterKind>();
        type.dtype = ReadElement(reader);
        type.ndim = reader.Read<int32_t>();
        type.encoding = reader.Read<TexelEncoding>();
        parameter.signature.offset = reader.Read<uint64_t>();
        kernel.parameter_offsets.push_back(parameter.signature.offset);
        parameter.cpp_type = reader.ReadText();
        parameter.element_struct = reader.ReadText();
    }

    kernel.is_differentiable = reader.Read<bool>();
    kernel.entry_parameters.resize(reader.Read<uint64_t>());
    for (EntryParameter& parameter : kernel.entry_parameters)
    {
        parameter.name = reader.ReadText();
        parameter.slang_type = reader.ReadText();
        parameter.semantic = reader.ReadText();
    }
    kernel.uses_reports = reader.Read<bool>();
    kernel.metal = ReadMetal(reader);

    return kernel;
}

void WriteGenericKernel(EntryWriter& writer, const GenericKernelSignature& kernel)
{
    writer.WriteText(kernel.name);
    writer.Write(kernel.block_shape);

    writer.Write<uint64_t>(kernel.type_parameters.size());
    for (const std::string& type_parameter : kernel.type_parameters)
        writer.WriteText(type_parameter);

    writer.Write<uint64_t>(kernel.parameters.size());
    for (const GenericParameter& parameter : kernel.parameters)
    {
        writer.WriteText(parameter.name);
        writer.Write(parameter.kind);
        writer.WriteText(parameter.type_parameter);
    }
}

GenericKernelSignature ReadGenericKernel(EntryReader& reader)
{
    GenericKernelSignature kernel = {};
    kernel.name = reader.ReadText();
    kernel.block_shape = reader.Read<std::array<uint32_t, 3>>();

    kernel.type_parameters.resize(reader.Read<uint64_t>());
    for (std::string& type_parameter : kernel.type_parameters)
        type_parameter = reader.ReadText();

    kernel.parameters.resize(reader.Read<uint64_t>());
    for (GenericParameter& parameter : kernel.parameters)
    {
        parameter.name = reader.ReadText();
        parameter.kind = reader.Read<ParameterKind>();
        parameter.type_parameter = reader.ReadText();
    }
    return kernel;
}

void WriteStruct(EntryWriter& writer, const StructLayout& layout)
{
    writer.WriteText(layout.name);
    writer.WriteText(layout.cpp_name);
    writer.Write<uint64_t>(layout.stride);

    writer.Write<uint64_t>(layout.fields.size());
    for (const CompiledField& field : layout.fields)
    {
        writer.WriteText(field.name);
        writer.Write<uint64_t>(field.offset);
        writer.Write<uint64_t>(field.size);
        writer.Write(field.dtype.has_value());
        if (field.dtype)
            WriteElement(writer, *field.dtype);
        writer.WriteText(field.struct_name);
    }
}

StructLayout ReadStruct(EntryReader& reader)
{
    StructLayout layout = {};
    layout.name = reader.ReadText();
    layout.cpp_name = reader.ReadText();
    layout.stride = reader.Read<uint64_t>();

    layout.fields.resize(reader.Read<uint64_t>());
    for (CompiledField& field : layout.fields)
    {
        field.name = reader.ReadText();
        field.offset = reader.Read<uint64_t>();
        field.size = reader.Read<uint64_t>();
        if (reader.Read<bool>())
            field.dtype = ReadElement(reader);
        field.struct_name = reader.ReadText();
    }

    return layout;
}

std::string NameSpirvFile(const CompiledKernel& kernel)
{
    return "." + kernel.name + ".spv";
}

std::string WriteSpirv(const std::vector<uint32_t>& spirv)
{
    return std::string(
        reinterpret_cast<const char*>(spirv.data()), spirv.size() * sizeof(uint32_t)
    );
}

std::vector<uint32_t> ReadSpirv(const std::string& bytes)
{
    if (bytes.size() % sizeof(uint32_t) != 0)
        throw CorruptEntryError("The cached SPIR-V is not a whole number of words");

    std::vector<uint32_t> spirv(bytes.size() / sizeof(uint32_t));
    std::memcpy(spirv.data(), bytes.data(), bytes.size());
    return spirv;
}

std::optional<std::string> WriteMeta(uint64_t key, const CompiledModule& module)
{
    EntryWriter writer;
    writer.Write(entry_magic);
    writer.Write(entry_format);
    writer.Write(key);

    writer.Write<uint64_t>(module.kernels.size());
    for (const CompiledKernel& kernel : module.kernels)
        WriteKernel(writer, kernel);

    writer.Write<uint64_t>(module.generic_kernels.size());
    for (const GenericKernelSignature& kernel : module.generic_kernels)
        WriteGenericKernel(writer, kernel);

    writer.Write<uint64_t>(module.structs.size());
    for (const StructLayout& layout : module.structs)
        WriteStruct(writer, layout);

    writer.Write<uint64_t>(module.printf_formats.hashes.size());
    for (uint32_t hash : module.printf_formats.hashes)
        writer.Write(hash);
    writer.WriteText(module.printf_formats.terminated_texts);

    if (!WriteDependencies(writer, module.dependencies))
        return std::nullopt;
    return writer.GetBytes();
}

std::optional<CompiledModule> ReadMeta(EntryReader& reader, const CacheEntry& entry)
{
    const bool has_magic = reader.Read<EntryMagic>() == entry_magic;
    const bool is_current = has_magic && reader.Read<uint32_t>() == entry_format;
    if (!is_current)
        throw CorruptEntryError("The cached module has an unknown format");

    if (reader.Read<uint64_t>() != entry.key)
    {
        LogDebug("Module {} {} was cached from different source", entry.name, entry.GetShortHash());
        return std::nullopt;
    }

    CompiledModule module;
    module.kernels.resize(reader.Read<uint64_t>());
    for (CompiledKernel& kernel : module.kernels)
        kernel = ReadKernel(reader);

    module.generic_kernels.resize(reader.Read<uint64_t>());
    for (GenericKernelSignature& kernel : module.generic_kernels)
        kernel = ReadGenericKernel(reader);

    module.structs.resize(reader.Read<uint64_t>());
    for (StructLayout& layout : module.structs)
        layout = ReadStruct(reader);

    module.printf_formats.hashes.resize(reader.Read<uint64_t>());
    for (uint32_t& hash : module.printf_formats.hashes)
        hash = reader.Read<uint32_t>();
    module.printf_formats.terminated_texts = reader.ReadText();

    const std::vector<Dependency> dependencies = ReadDependencies(reader);
    reader.RequireEnd();
    for (const Dependency& dependency : dependencies)
        module.dependencies.push_back(dependency.path);

    if (!AreUnchanged(dependencies))
    {
        LogDebug("Module {} {} has a changed include file", entry.name, entry.GetShortHash());
        return std::nullopt;
    }

    return module;
}

SlangCompiler& AccessCompiler()
{
    static SlangCompiler& compiler_that_outlives_workers = *new SlangCompiler();
    return compiler_that_outlives_workers;
}

const SlangCompiler& PrepareCompiler()
{
    std::vector<SourceFile> headers = ListEmbeddedHeaders();
    const std::vector<SourceFile> added = ListAddedHeaders();
    headers.insert(headers.end(), added.begin(), added.end());

    SlangCompiler& compiler = AccessCompiler();
    compiler.SetFiles(std::move(headers));
    return compiler;
}

void AppendHeaders(ContentHash& hash, const std::vector<SourceFile>& headers)
{
    for (const SourceFile& header : headers)
    {
        hash.Append(header.path);
        hash.Append(header.text);
    }
}

std::mutex& AccessCompilerMutex()
{
    static std::mutex mutex;
    return mutex;
}

std::optional<CompiledModule> LoadCachedModule(const DiskCache& cache, const CacheEntry& entry)
{
    std::optional<std::string> meta = cache.Load(entry, ".meta");
    std::optional<std::string> cuda_source = cache.Load(entry, ".cu");
    std::optional<std::string> ir = cache.Load(entry, ".ir");
    if (!meta || !cuda_source || !ir)
        return std::nullopt;

    EntryReader reader(std::move(*meta));
    try
    {
        std::optional<CompiledModule> module = ReadMeta(reader, entry);
        if (!module)
            return std::nullopt;

        for (CompiledKernel& kernel : module->kernels)
        {
            const std::optional<std::string> spirv = cache.Load(entry, NameSpirvFile(kernel));
            if (!spirv)
                return std::nullopt;
            kernel.spirv = ReadSpirv(*spirv);
        }
        module->cuda_source = std::move(*cuda_source);
        module->ir = std::move(*ir);
        return module;
    }
    catch (const CorruptEntryError& error)
    {
        LogDebug(
            "Module {} {} has a corrupt cache entry, {}",
            entry.name,
            entry.GetShortHash(),
            error.what()
        );
        return std::nullopt;
    }
}

void StoreCachedModule(
    const DiskCache& cache,
    const CacheEntry& entry,
    const std::string& source,
    const CompiledModule& module
)
{
    const std::optional<std::string> meta = WriteMeta(entry.key, module);
    if (!meta)
        return;

    std::map<std::string, std::string> files = {
        {".slang", source}, {".cu", module.cuda_source}, {".ir", module.ir}, {".meta", *meta}
    };
    for (const CompiledKernel& kernel : module.kernels)
        files.emplace(NameSpirvFile(kernel), WriteSpirv(kernel.spirv));
    cache.Store(entry, files);
}

std::optional<std::string> WriteCall(uint64_t key, const SlangCallResult& result)
{
    EntryWriter writer;
    writer.Write(entry_magic);
    writer.Write(entry_format);
    writer.Write(key);

    writer.WriteText(result.type);
    writer.Write(result.dtype.has_value());
    if (result.dtype)
        WriteElement(writer, *result.dtype);
    writer.Write(result.is_differentiable);

    if (!WriteDependencies(writer, result.dependencies))
        return std::nullopt;
    return writer.GetBytes();
}

std::optional<SlangCallResult> LoadCachedCall(const DiskCache& cache, const CacheEntry& entry)
{
    std::optional<std::string> bytes = cache.Load(entry, ".call");
    if (!bytes)
        return std::nullopt;

    EntryReader reader(std::move(*bytes));
    try
    {
        const bool is_current = reader.Read<EntryMagic>() == entry_magic &&
                                reader.Read<uint32_t>() == entry_format &&
                                reader.Read<uint64_t>() == entry.key;
        if (!is_current)
            return std::nullopt;

        SlangCallResult result = {};
        result.type = reader.ReadText();
        if (reader.Read<bool>())
            result.dtype = ReadElement(reader);
        result.is_differentiable = reader.Read<bool>();

        const std::vector<Dependency> dependencies = ReadDependencies(reader);
        reader.RequireEnd();
        if (!AreUnchanged(dependencies))
            return std::nullopt;
        for (const Dependency& dependency : dependencies)
            result.dependencies.push_back(dependency.path);
        return result;
    }
    catch (const CorruptEntryError& error)
    {
        LogDebug(
            "Call {} {} has a corrupt cache entry, {}",
            entry.name,
            entry.GetShortHash(),
            error.what()
        );
        return std::nullopt;
    }
}

void LogMissingMetal(const CacheEntry& entry, const CompiledModule& module)
{
    for (const CompiledKernel& kernel : module.kernels)
        if (!kernel.metal.diagnostics.empty())
            LogDebug(
                "Kernel {} of module {} {} has no Metal code\n{}",
                kernel.name,
                entry.name,
                entry.GetShortHash(),
                kernel.metal.diagnostics
            );
}

}  // namespace

KernelCode DescribeKernelCode(const CompiledModule& module, const CompiledKernel& kernel)
{
    KernelCode code = {};
    code.name = kernel.name.c_str();
    code.block_shape = kernel.block_shape;
    code.parameter_size = kernel.parameter_size;
    code.parameter_offsets = kernel.parameter_offsets.data();
    code.parameter_count = kernel.parameter_offsets.size();
    code.spirv = kernel.spirv.data();
    code.spirv_word_count = kernel.spirv.size();
    code.cuda_source = module.cuda_source.data();
    code.cuda_size = module.cuda_source.size();
    code.hash = kernel.hash;
    code.max_registers = kernel.max_registers;
    code.metal = {
        kernel.metal.source.data(),
        kernel.metal.source.size(),
        kernel.metal.parameter_slot,
        kernel.metal.parameter_moves.data(),
        kernel.metal.parameter_moves.size()
    };
    code.printf_formats = {
        module.printf_formats.hashes.data(),
        module.printf_formats.terminated_texts.c_str(),
        module.printf_formats.hashes.size()
    };
    code.uses_reports = kernel.uses_reports;
    return code;
}

ContentHash StartCacheKey()
{
    const BuildInfo& build = GetBuildInfo();
    ContentHash hash;
    hash.Append(build.full_version);
    hash.Append(build.commit);
    hash.Append(AccessCompiler().GetVersion());
    AppendHeaders(hash, ListEmbeddedHeaders());
    return hash;
}

uint64_t MakeCacheKey(const SlangSource& source)
{
    ContentHash hash = StartCacheKey();
    AppendHeaders(hash, ListAddedHeaders());
    hash.Append(source.path.generic_u8string());
    hash.Append(source.text);
    for (const std::filesystem::path& directory : source.include_directories)
        hash.Append(directory.generic_u8string());
    for (const std::string& macro : source.macros)
        hash.Append(macro);
    return hash.GetValue();
}

SlangCallResult DescribeOrLoadCall(const SlangSource& source, const SlangCall& call)
{
    const std::lock_guard<std::mutex> lock(AccessCompilerMutex());

    const uint64_t source_key = MakeCacheKey(source);
    ContentHash key;
    key.Append(&source_key, sizeof(source_key));
    key.Append(call.function);
    for (const std::string& type : call.argument_types)
        key.Append(type);

    const CacheEntry entry = {"call", key.GetValue()};
    const DiskCache cache(GetKernelCacheDirectory(), GetKernelCacheSizeLimit());
    if (std::optional<SlangCallResult> cached = LoadCachedCall(cache, entry))
    {
        cache.MarkUsed(entry);
        return std::move(*cached);
    }

    SlangCallResult result = PrepareCompiler().DescribeCall(source, call);
    if (const std::optional<std::string> bytes = WriteCall(entry.key, result))
        cache.Store(entry, {{".call", *bytes}});
    return result;
}

CompiledModule CompileOrLoadModule(
    const CacheEntry& entry,
    const std::string& source,
    const CompileStep& compile
)
{
    const Stopwatch stopwatch;
    const std::string load = FormatText("Module {} {} load", entry.name, entry.GetShortHash());
    const DiskCache cache(GetKernelCacheDirectory(), GetKernelCacheSizeLimit());
    const auto find_cached = [&] {
        std::optional<CompiledModule> cached = LoadCachedModule(cache, entry);
        if (cached)
        {
            cache.MarkUsed(entry);
            LogInfo("{} took {}  (cached)", load, stopwatch.FormatElapsed());
        }
        return cached;
    };

    if (std::optional<CompiledModule> cached = find_cached())
        return std::move(*cached);

    const std::lock_guard<std::mutex> lock(AccessCompilerMutex());
    if (std::optional<CompiledModule> stored_while_waiting = find_cached())
        return std::move(*stored_while_waiting);

    try
    {
        CompiledModule compiled = compile(PrepareCompiler());
        if (!compiled.cuda_diagnostics.empty())
            LogDebug(
                "Module {} {} has no CUDA or HIP code\n{}",
                entry.name,
                entry.GetShortHash(),
                compiled.cuda_diagnostics
            );
        LogMissingMetal(entry, compiled);
        StoreCachedModule(cache, entry, source, compiled);
        LogInfo("{} took {}  (compiled)", load, stopwatch.FormatElapsed());
        return compiled;
    }
    catch (const std::exception&)
    {
        LogInfo("{} took {}  (error)", load, stopwatch.FormatElapsed());
        throw;
    }
}

CompiledModule CompileOrLoadSpecialization(const SlangSpecialization& specialization, uint64_t key)
{
    std::string listed_types;
    for (const std::string& type_argument : specialization.type_arguments)
        listed_types += type_argument + "\n";

    const std::string label = specialization.module.name + "." + specialization.kernel;
    return CompileOrLoadModule({label, key}, listed_types, [&](const SlangCompiler& compiler) {
        return compiler.Specialize(specialization);
    });
}

}  // namespace chrono_compute

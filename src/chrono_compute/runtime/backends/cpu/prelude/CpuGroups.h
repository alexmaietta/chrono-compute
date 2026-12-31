// SPDX-License-Identifier: BSD-3-Clause

#define blockIdx cpu_thread.block_index
#define blockDim cpu_thread.GetBlockShape()
#define threadIdx cpu_thread.thread_index

#if defined(_MSC_VER)
#define CPU_UNREACHABLE() __assume(false)
#else
#define CPU_UNREACHABLE() __builtin_unreachable()
#endif

enum class CpuThreading { Separate, Cooperating };

template <uint32_t X, uint32_t Y, uint32_t Z>
struct CpuThread {
    static constexpr uint32_t x = X;
    static constexpr uint32_t y = Y;
    static constexpr uint32_t z = Z;

    static constexpr Vector<uint, 3> GetBlockShape()
    {
        return {X, Y, Z};
    }

    Vector<uint, 3> block_index;
    Vector<uint, 3> thread_index;
};

template <typename T, typename = void>
struct CpuRowView {
    static constexpr bool is_row = false;

    static bool IsPacked(const T&)
    {
        return true;
    }

    static void FixStride(T&) {}

    static int32_t GetExtent(const T&)
    {
        return INT32_MAX;
    }
};

template <typename T>
struct CpuRowView<
    T,
    ::std::enable_if_t<::std::is_same_v<decltype(T::shape_0), FixedArray<int, 1>>&& ::std::
                           is_same_v<decltype(T::strides_0), FixedArray<int, 1>>&& ::std::
                               is_pointer_v<decltype(T::data_0)>>> {
    static constexpr bool is_row = true;
    static constexpr int element_size = sizeof(::std::remove_pointer_t<decltype(T::data_0)>);

    static bool IsPacked(const T& view)
    {
        return view.strides_0[0] == element_size;
    }

    static void FixStride(T& view)
    {
        view.strides_0[0] = element_size;
    }

    static int32_t GetExtent(const T& view)
    {
        return view.shape_0[0];
    }
};

template <size_t... Offsets>
struct CpuOffsets {};

template <auto Entry, CpuThreading Threading, typename Offsets>
class CpuKernelRunner;

template <
    typename Thread,
    typename... Arguments,
    void (*Entry)(Thread, Arguments...),
    CpuThreading Threading,
    size_t... Offsets>
class CpuKernelRunner<Entry, Threading, CpuOffsets<Offsets...>> {
  public:
    static void Run(const CpuGroupLaunch& launch)
    {
        const ArgumentTuple arguments = {
            ReadArgument<Arguments>(static_cast<const char*>(launch.parameters) + Offsets)...
        };
        if constexpr (thread_count == 1 || Threading == CpuThreading::Separate)
        {
            block_scheduler = nullptr;
            const int64_t first = RunInsideRows(launch, arguments);
            ForEachBlock(launch, first, [&](const Vector<uint, 3>& block) {
                for (uint32_t thread = 0; thread < thread_count; ++thread)
                    RunThread(arguments, block, LocateThread(thread));
            });
        }
        else
        {
            CpuBlockScheduler& scheduler = launch.get_block_scheduler();
            block_scheduler = &scheduler;
            ForEachBlock(launch, launch.begin, [&](const Vector<uint, 3>& index) {
                const Block block = {arguments, index};
                scheduler.Run({&RunBlockThread, &block, thread_count});
            });
        }
    }

  private:
    using ArgumentTuple = ::std::tuple<Arguments...>;

    struct Block {
        const ArgumentTuple& arguments;
        Vector<uint, 3> index;
    };

    static constexpr uint32_t thread_count = Thread::x * Thread::y * Thread::z;
    static constexpr bool has_rows = (false || ... || CpuRowView<Arguments>::is_row);

    template <typename T>
    static T ReadArgument(const char* source)
    {
        T argument;
        ::memcpy(&argument, source, sizeof(T));
        return argument;
    }

    static Vector<uint, 3> LocateThread(uint32_t thread)
    {
        const uint32_t row = thread / Thread::x;
        return {thread % Thread::x, row % Thread::y, row / Thread::y};
    }

    static void RunThread(
        const ArgumentTuple& arguments,
        const Vector<uint, 3>& block,
        const Vector<uint, 3>& thread
    )
    {
        ::std::apply(
            [&](const Arguments&... values) { Entry(Thread{block, thread}, values...); }, arguments
        );
    }

    static void RunBlockThread(const void* source, uint32_t thread)
    {
        const Block& block = *static_cast<const Block*>(source);
        RunThread(block.arguments, block.index, LocateThread(thread));
    }

    template <typename Visit>
    static void ForEachBlock(const CpuGroupLaunch& launch, int64_t begin, const Visit& visit)
    {
        const int64_t row_length = launch.grid[0];
        const int64_t column_length = launch.grid[1];
        for (int64_t index = begin; index < launch.end;)
        {
            const int64_t row = index / row_length;
            const int64_t row_begin = row * row_length;
            const int64_t row_end =
                launch.end < row_begin + row_length ? launch.end : row_begin + row_length;
            const uint32_t first = uint32_t(index - row_begin);
            const uint32_t end = uint32_t(row_end - row_begin);
            const uint32_t y = uint32_t(row % column_length);
            const uint32_t z = uint32_t(row / column_length);

            for (uint32_t x = first; x < end; ++x)
                visit(Vector<uint, 3>{x, y, z});
            index = row_end;
        }
    }

    static int32_t FindShortestRow(const ArgumentTuple& arguments)
    {
        int32_t shortest = INT32_MAX;
        ::std::apply(
            [&](const Arguments&... values) {
                const int32_t extents[] = {CpuRowView<Arguments>::GetExtent(values)...};
                for (const int32_t extent : extents)
                    shortest = extent < shortest ? extent : shortest;
            },
            arguments
        );
        return shortest;
    }

    static bool IsInsideRows(const ArgumentTuple& arguments, int32_t index)
    {
        return ::std::apply(
            [&](const Arguments&... values) {
                return (true && ... && (index < CpuRowView<Arguments>::GetExtent(values)));
            },
            arguments
        );
    }

    static bool HasPackedRows(const ArgumentTuple& arguments)
    {
        return ::std::apply(
            [](const Arguments&... values) {
                return (true && ... && CpuRowView<Arguments>::IsPacked(values));
            },
            arguments
        );
    }

    static int64_t RunInsideRows(const CpuGroupLaunch& launch, const ArgumentTuple& arguments)
    {
        constexpr bool can_index_by_thread = has_rows && Thread::y == 1 && Thread::z == 1;
        if constexpr (can_index_by_thread)
        {
            const bool is_one_row = launch.grid[1] == 1 && launch.grid[2] == 1;
            const int64_t inside = FindShortestRow(arguments) / int64_t(Thread::x);
            const int64_t end = launch.end < inside ? launch.end : inside;
            if (is_one_row && launch.begin < end && HasPackedRows(arguments))
            {
                RunPackedRows(launch.begin, end, arguments);
                return end;
            }
        }
        return launch.begin;
    }

    static void RunPackedRows(int64_t begin, int64_t end, ArgumentTuple arguments)
    {
        ::std::apply(
            [](Arguments&... values) { (CpuRowView<Arguments>::FixStride(values), ...); }, arguments
        );
        for (uint32_t block = uint32_t(begin); block < uint32_t(end); ++block)
        {
            for (uint32_t thread = 0; thread < Thread::x; ++thread)
            {
                const int32_t index = int32_t(block * Thread::x + thread);
                if (!IsInsideRows(arguments, index))
                    CPU_UNREACHABLE();
                RunThread(arguments, {block, 0, 0}, {thread, 0, 0});
            }
        }
    }
};

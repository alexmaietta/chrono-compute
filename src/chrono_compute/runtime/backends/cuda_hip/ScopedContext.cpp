// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/ScopedContext.h"

namespace chrono_compute {

ScopedContext::ScopedContext(const DriverApi& api, void* context, const std::string& alias)
    : m_api(api),
      m_alias(alias),
      m_error_code(api.get_context.call(&m_previous))
{
    const bool is_current = m_previous == context;
    if (m_error_code != 0 || is_current)
        return;

    m_error_code = m_api.set_context.call(context);
    m_has_switched = m_error_code == 0;
}

ScopedContext::~ScopedContext()
{
    if (m_has_switched)
        m_api.Warn(m_api.set_context.call(m_previous), m_api.set_context.name, m_alias);
}

int ScopedContext::GetErrorCode() const
{
    return m_error_code;
}

}  // namespace chrono_compute

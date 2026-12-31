// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <mutex>
#include <typeindex>
#include <unordered_map>

namespace chrono_compute {

class Attachments {
  public:
    template <typename T, typename Create>
    std::shared_ptr<T> FindOrCreate(const Create& create)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        std::shared_ptr<void>& attached = m_attached[typeid(T)];
        if (!attached)
            attached = std::shared_ptr<T>(create());
        return std::static_pointer_cast<T>(attached);
    }

    template <typename T>
    std::shared_ptr<T> Find() const
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        const auto found = m_attached.find(typeid(T));
        return found == m_attached.end() ? nullptr : std::static_pointer_cast<T>(found->second);
    }

  private:
    mutable std::mutex m_mutex;
    std::unordered_map<std::type_index, std::shared_ptr<void>> m_attached;
};

}  // namespace chrono_compute

// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/message.h"

#include <utility>

#include "chrono_compute/util/handle.h"

namespace chrono_compute::util {

Message::Message(std::vector<std::byte> bytes)
    : m_bytes(std::make_shared<const std::vector<std::byte>>(std::move(bytes))) {}

Span<const std::byte> Message::Bytes() const {
    if (!m_bytes) {
        return {};
    }
    return *m_bytes;
}

const std::vector<intptr_t>& Message::Handles() const {
    static const std::vector<intptr_t> kNone;
    return m_handles ? *m_handles : kNone;
}

Message& Message::Attach(std::vector<intptr_t> handles) {
    m_handles = std::make_shared<const std::vector<intptr_t>>(std::move(handles));
    return *this;
}

Message& Message::Adopt(std::vector<intptr_t> handles) {
    const auto releaseOnLastCopy = [](const std::vector<intptr_t>* adopted) {
        ReleaseHandles(*adopted);
        delete adopted;
    };
    m_handles = std::shared_ptr<const std::vector<intptr_t>>(
        new std::vector<intptr_t>(std::move(handles)), releaseOnLastCopy);
    return *this;
}

} // namespace chrono_compute::util

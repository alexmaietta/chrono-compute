// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

#include "chrono_compute/runtime/backends/vulkan/VulkanCheck.h"

typedef struct _XDisplay Display;
typedef unsigned long Window;
typedef unsigned long VisualID;
typedef struct xcb_connection_t xcb_connection_t;
typedef uint32_t xcb_window_t;
typedef uint32_t xcb_visualid_t;

#include <vulkan/vulkan_wayland.h>
#include <vulkan/vulkan_xcb.h>
#include <vulkan/vulkan_xlib.h>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>

#include <vulkan/vulkan_win32.h>
#endif

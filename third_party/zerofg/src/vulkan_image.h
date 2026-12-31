#pragma once

#include <cstdint>

#include "zerofg/zerofg.h"
#include "vulkan_dispatch.h"

namespace zerofg {

// Both picture paths blit from normalized or floating-point color. BLIT_DST
// alone also admits integer destinations, which cannot receive that conversion.
// Keep the ordinary uncompressed color formats, without depth/stencil or YCbCr.
inline constexpr bool IsColorBlitTarget(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8_SINT:
    case VK_FORMAT_B8G8R8_UINT: case VK_FORMAT_B8G8R8_SINT:
    case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_B8G8R8A8_UINT: case VK_FORMAT_B8G8R8A8_SINT:
    case VK_FORMAT_A8B8G8R8_UINT_PACK32: case VK_FORMAT_A8B8G8R8_SINT_PACK32:
    case VK_FORMAT_A2R10G10B10_UINT_PACK32: case VK_FORMAT_A2R10G10B10_SINT_PACK32:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_A2B10G10R10_SINT_PACK32:
    case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16B16_UINT: case VK_FORMAT_R16G16B16_SINT:
    case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT:
    case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_R64_UINT: case VK_FORMAT_R64_SINT:
    case VK_FORMAT_R64G64_UINT: case VK_FORMAT_R64G64_SINT:
    case VK_FORMAT_R64G64B64_UINT: case VK_FORMAT_R64G64B64_SINT:
    case VK_FORMAT_R64G64B64A64_UINT: case VK_FORMAT_R64G64B64A64_SINT:
      return false;
    case VK_FORMAT_A4R4G4B4_UNORM_PACK16: case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
    case VK_FORMAT_R10X6_UNORM_PACK16: case VK_FORMAT_R10X6G10X6_UNORM_2PACK16:
    case VK_FORMAT_R12X4_UNORM_PACK16: case VK_FORMAT_R12X4G12X4_UNORM_2PACK16:
#ifdef VK_KHR_maintenance5
    case VK_FORMAT_A8_UNORM_KHR: case VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR:
#endif
      return true;
    default:
      return format >= VK_FORMAT_R4G4_UNORM_PACK8 && format <= VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
  }
}

class OwnedImage {
 public:
  OwnedImage() = default;

  ~OwnedImage() = default;

  OwnedImage(const OwnedImage&) = delete;
  OwnedImage& operator=(const OwnedImage&) = delete;

  Status Create(const VulkanContext& vulkan,
                const VulkanDispatch& dispatch,
                uint32_t width,
                uint32_t height,
                VkFormat format,
                VkImageUsageFlags usage,
                uint32_t layers = 1) {
    if (vulkan.physical_device == VK_NULL_HANDLE ||
        vulkan.device == VK_NULL_HANDLE ||
        width == 0 || height == 0 || layers == 0 ||
        format == VK_FORMAT_UNDEFINED) {
      return Status::kInvalidArgument;
    }

    Destroy(vulkan, dispatch);

    VkImageCreateInfo image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = format;
    image_info.extent = {width, height, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = layers;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = usage;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    // A format and usage combination can have a smaller limit than
    // maxImageDimension2D. Check once per allocation, including lazy images.
    VkImageFormatProperties limits{};
    const auto result = dispatch.get_physical_device_image_format_properties(
        vulkan.physical_device, format, image_info.imageType, image_info.tiling,
        usage, image_info.flags, &limits);
    if (result == VK_ERROR_FORMAT_NOT_SUPPORTED) return Status::kUnsupported;
    if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
      return Status::kOutOfMemory;
    if (result != VK_SUCCESS) return Status::kVulkanError;
    if (width > limits.maxExtent.width || height > limits.maxExtent.height ||
        layers > limits.maxArrayLayers || !(limits.sampleCounts & image_info.samples))
      return Status::kUnsupported;

    if (dispatch.create_image(
            vulkan.device, &image_info, vulkan.allocator, &image_) !=
        VK_SUCCESS) {
      return Status::kVulkanError;
    }

    VkMemoryRequirements requirements{};
    dispatch.get_image_memory_requirements(
        vulkan.device, image_, &requirements);

    VkPhysicalDeviceMemoryProperties memory_properties{};
    dispatch.get_physical_device_memory_properties(
        vulkan.physical_device, &memory_properties);

    uint32_t memory_type_index = UINT32_MAX;

    for (uint32_t i = 0; i < memory_properties.memoryTypeCount; ++i) {
      const bool supported =
          (requirements.memoryTypeBits & (1u << i)) != 0;
      const bool device_local =
          (memory_properties.memoryTypes[i].propertyFlags &
           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

      if (supported && device_local) {
        memory_type_index = i;
        break;
      }
    }

    if (memory_type_index == UINT32_MAX) {
      for (uint32_t i = 0; i < memory_properties.memoryTypeCount; ++i) {
        if ((requirements.memoryTypeBits & (1u << i)) != 0) {
          memory_type_index = i;
          break;
        }
      }
    }

    if (memory_type_index == UINT32_MAX) {
      Destroy(vulkan, dispatch);
      return Status::kUnsupported;
    }

    VkMemoryAllocateInfo allocate_info{};
    allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate_info.allocationSize = requirements.size;
    allocate_info.memoryTypeIndex = memory_type_index;

    if (dispatch.allocate_memory(
            vulkan.device, &allocate_info, vulkan.allocator, &memory_) !=
        VK_SUCCESS) {
      Destroy(vulkan, dispatch);
      return Status::kOutOfMemory;
    }

    if (dispatch.bind_image_memory(
            vulkan.device, image_, memory_, 0) != VK_SUCCESS) {
      Destroy(vulkan, dispatch);
      return Status::kVulkanError;
    }

    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = image_;
    view_info.viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = format;
    view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    view_info.subresourceRange.baseMipLevel = 0;
    view_info.subresourceRange.levelCount = 1;
    view_info.subresourceRange.baseArrayLayer = 0;
    view_info.subresourceRange.layerCount = layers;

    if (dispatch.create_image_view(
            vulkan.device, &view_info, vulkan.allocator, &view_) !=
        VK_SUCCESS) {
      Destroy(vulkan, dispatch);
      return Status::kVulkanError;
    }

    width_ = width;
    height_ = height;
    format_ = format;

    return Status::kSuccess;
  }

  void Destroy(const VulkanContext& vulkan,
               const VulkanDispatch& dispatch) {
    if (vulkan.device == VK_NULL_HANDLE) {
      return;
    }

    if (view_ != VK_NULL_HANDLE) {
      dispatch.destroy_image_view(
          vulkan.device, view_, vulkan.allocator);
      view_ = VK_NULL_HANDLE;
    }

    if (image_ != VK_NULL_HANDLE) {
      dispatch.destroy_image(
          vulkan.device, image_, vulkan.allocator);
      image_ = VK_NULL_HANDLE;
    }

    if (memory_ != VK_NULL_HANDLE) {
      dispatch.free_memory(
          vulkan.device, memory_, vulkan.allocator);
      memory_ = VK_NULL_HANDLE;
    }

    width_ = 0;
    height_ = 0;
    format_ = VK_FORMAT_UNDEFINED;
  }

  VkImage image() const { return image_; }
  VkImageView view() const { return view_; }
  VkFormat format() const { return format_; }
  uint32_t width() const { return width_; }
  uint32_t height() const { return height_; }

 private:
  VkImage image_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  VkImageView view_ = VK_NULL_HANDLE;

  VkFormat format_ = VK_FORMAT_UNDEFINED;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
};

}  // namespace zerofg



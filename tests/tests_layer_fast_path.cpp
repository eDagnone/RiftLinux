// SPDX-FileCopyrightText: 2026 Ethan Dagnone <ethandagnone@gmail.com>
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief Two projection layers read by the distortion pass itself look as they do through the layer squasher.
 */

#include "catch_amalgamated.hpp"

#include "vktest_init_bundle.hpp"

#include "math/m_api.h"
#include "math/m_mathinclude.h"
#include "render/render_interface.h"
#include "render/render_output_settings.h"
#include "render/shaders/render_shaders_interface.h"
#include "util/comp_layer_accum.h"
#include "util/comp_render.h"
#include "util/comp_swapchain.h"
#include "util/u_device.h"
#include "util/u_distortion_mesh.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

namespace {

constexpr uint32_t kSource = 512;
constexpr uint32_t kPanel = 384; // Per eye: 1.33 source texels a pixel, as with some supersampling.
constexpr VkImageSubresourceRange kColor = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

struct Pixel
{
	float r, g, b, a;
};
using Picture = std::function<Pixel(float u, float v)>;

float
wave(float x)
{
	return 0.5f + 0.5f * std::sin(x);
}

// Smooth, so that sampling it once or twice makes no difference worth mentioning; the alpha runs to nothing at the
// edges.
Pixel
room(float u, float v)
{
	return {wave(9.0f * u), wave(7.0f * v + 1.0f), wave(8.0f * (u + v)), 1.0f};
}

Pixel
overlay(float u, float v)
{
	const float a = std::pow(std::sin((float)M_PI * u) * std::sin((float)M_PI * v), 2.0f);
	return {wave(11.0f * v + 2.0f), wave(6.0f * u), 0.2f, a};
}

Pixel
overlay_premultiplied(float u, float v)
{
	const Pixel p = overlay(u, v);
	return {p.r * p.a, p.g * p.a, p.b * p.a, p.a};
}

struct Bench
{
	unique_vk_bundle vk = makeVkBundle();
	bool have_vk = false;
	struct xrt_device *xdev = nullptr;
	struct render_shaders shaders = {};
	std::unique_ptr<struct render_resources> r{new render_resources{}};
	struct render_scratch_images scratch = {};
	VkCommandPool pool = VK_NULL_HANDLE;
	VkImage target = VK_NULL_HANDLE;
	VkDeviceMemory target_mem = VK_NULL_HANDLE;
	VkImageView target_view = VK_NULL_HANDLE;
	struct xrt_fov fov = {-0.8f, 0.7f, 0.75f, -0.8f};

	struct Source
	{
		struct comp_swapchain sc = {};
		VkImage image = VK_NULL_HANDLE;
		VkDeviceMemory mem = VK_NULL_HANDLE;
		VkImageView views[2] = {};
	};
	std::vector<std::unique_ptr<Source>> sources;

	bool
	init()
	{
		have_vk = vktest_init_bundle(vk.get());
		if (!have_vk) {
			return false;
		}

		xdev = U_DEVICE_ALLOCATE(struct xrt_device, U_DEVICE_ALLOC_HMD, 0, 0);
		xdev->hmd->view_count = 2;
		for (uint32_t i = 0; i < 2; i++) {
			xdev->hmd->views[i].display = {kPanel, kPanel};
			xdev->hmd->views[i].viewport = {i * kPanel, 0, kPanel, kPanel};
			xdev->hmd->views[i].rot = u_device_rotation_ident;
			xdev->hmd->distortion.fov[i] = fov;
		}
		u_distortion_mesh_set_none(xdev);

		REQUIRE(render_shaders_load(&shaders, vk.get()));
		REQUIRE(render_resources_init(r.get(), &shaders, vk.get(), xdev));
		REQUIRE(render_distortion_images_ensure(r.get(), vk.get(), xdev, false));
		REQUIRE(render_scratch_images_ensure(r.get(), &scratch, {kSource, kSource}));

		VkCommandPoolCreateInfo pool_info = {};
		pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		pool_info.queueFamilyIndex = vk->main_queue->family_index;
		REQUIRE(vk->vkCreateCommandPool(vk->device, &pool_info, nullptr, &pool) == VK_SUCCESS);

		const VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
		REQUIRE(vk_create_image_simple(vk.get(), {2 * kPanel, kPanel}, format,
		                               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
		                               &target_mem, &target) == VK_SUCCESS);
		REQUIRE(vk_create_view(vk.get(), target, VK_IMAGE_VIEW_TYPE_2D, format, kColor, &target_view) ==
		        VK_SUCCESS);
		return true;
	}

	~Bench()
	{
		if (!have_vk) {
			return;
		}
		vk->vkDeviceWaitIdle(vk->device);
		for (auto &s : sources) {
			vk->vkDestroyImageView(vk->device, s->views[0], nullptr);
			vk->vkDestroyImageView(vk->device, s->views[1], nullptr);
			vk->vkDestroyImage(vk->device, s->image, nullptr);
			vk->vkFreeMemory(vk->device, s->mem, nullptr);
		}
		vk->vkDestroyImageView(vk->device, target_view, nullptr);
		vk->vkDestroyImage(vk->device, target, nullptr);
		vk->vkFreeMemory(vk->device, target_mem, nullptr);
		vk->vkDestroyCommandPool(vk->device, pool, nullptr);
		if (r->vk != nullptr) {
			render_scratch_images_fini(r.get(), &scratch);
			render_resources_fini(r.get());
			render_shaders_fini(&shaders, vk.get());
		}
		u_device_free(xdev);
	}

	void
	run(const std::function<void(VkCommandBuffer)> &record)
	{
		VkCommandBuffer cmd = VK_NULL_HANDLE;
		REQUIRE(vk_cmd_create_and_begin_cmd_buffer_locked(vk.get(), pool, 0, &cmd) == VK_SUCCESS);
		record(cmd);
		REQUIRE(vk_cmd_end_submit_wait_and_free_cmd_buffer_locked(vk.get(), vk->main_queue, pool, cmd) ==
		        VK_SUCCESS);
	}

	struct xrt_swapchain *
	add_source(const Picture &picture, uint32_t size = kSource)
	{
		sources.emplace_back(new Source);
		Source &s = *sources.back();
		const VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
		const VkDeviceSize bytes = size * size * 8;
		REQUIRE(vk_create_image_simple(vk.get(), {size, size}, format,
		                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &s.mem,
		                               &s.image) == VK_SUCCESS);

		struct render_buffer buffer = {};
		REQUIRE(render_buffer_init(vk.get(), &buffer, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		                           bytes) == VK_SUCCESS);
		REQUIRE(render_buffer_map(vk.get(), &buffer) == VK_SUCCESS);
		uint16_t *to = (uint16_t *)buffer.mapped;
		for (uint32_t y = 0; y < size; y++) {
			for (uint32_t x = 0; x < size; x++) {
				const Pixel p = picture((x + 0.5f) / size, (y + 0.5f) / size);
				for (float value : {p.r, p.g, p.b, p.a}) {
					*to++ = to_half(value);
				}
			}
		}
		run([&](VkCommandBuffer cmd) {
			vk_cmd_image_barrier_gpu_locked(vk.get(), cmd, s.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
			                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			                                kColor);
			VkBufferImageCopy copy = {};
			copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
			copy.imageExtent = {size, size, 1};
			vk->vkCmdCopyBufferToImage(cmd, buffer.buffer, s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
			                           &copy);
			vk_cmd_image_barrier_gpu_locked(vk.get(), cmd, s.image, VK_ACCESS_TRANSFER_WRITE_BIT,
			                                VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kColor);
		});
		render_buffer_fini(vk.get(), &buffer);

		// As comp_swapchain makes them: with the image's alpha and with 1 for it.
		const VkComponentMapping opaque = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
		                                   VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_ONE};
		REQUIRE(vk_create_view(vk.get(), s.image, VK_IMAGE_VIEW_TYPE_2D, format, kColor, &s.views[0]) ==
		        VK_SUCCESS);
		REQUIRE(vk_create_view_swizzle(vk.get(), s.image, VK_IMAGE_VIEW_TYPE_2D, format, kColor, opaque,
		                               &s.views[1]) == VK_SUCCESS);
		s.sc.vk = vk.get();
		s.sc.vkic.image_count = 1;
		s.sc.vkic.info.width = size;
		s.sc.vkic.info.height = size;
		s.sc.vkic.images[0].handle = s.image;
		s.sc.images[0].views.alpha = &s.views[0];
		s.sc.images[0].views.no_alpha = &s.views[1];
		s.sc.images[0].array_size = 1;
		return &s.sc.base.base;
	}

	static uint16_t
	to_half(float value)
	{
		// Only what the pictures hold: 0 to 1.
		if (value < 6.1e-5f) {
			return 0;
		}
		int e = 0;
		const float m = std::frexp(value, &e); // 0.5 to 1
		return (uint16_t)(((e + 14) << 10) + (int)((m * 2.0f - 1.0f) * 1024.0f));
	}

	static float
	from_half(uint16_t h)
	{
		const int e = (h >> 10) & 31;
		const int m = h & 1023;
		const float v = e == 0 ? std::ldexp((float)m, -24) : std::ldexp(1.0f + m / 1024.0f, e - 15);
		return (h & 0x8000) != 0 ? -v : v;
	}

	//! What the panel gets, RGBA.
	std::vector<float>
	render(const std::vector<struct comp_layer> &layers, bool fast_path)
	{
		// The head turned on since the layers were drawn, and on while the panel is lit.
		struct xrt_pose begin = XRT_POSE_IDENTITY;
		struct xrt_pose end = XRT_POSE_IDENTITY;
		const struct xrt_vec3 up = {0.0f, 1.0f, 0.0f};
		math_quat_from_angle_vector(0.03f, &up, &begin.orientation);
		math_quat_from_angle_vector(0.035f, &up, &end.orientation);
		const struct xrt_pose eye = XRT_POSE_IDENTITY;

		struct comp_render_dispatch_data d;
		comp_render_initial_init(&d, fast_path, true);
		const struct render_viewport_data squash = {0, 0, kSource, kSource};
		comp_render_cs_add_target(&d, target, target_view, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		for (uint32_t i = 0; i < 2; i++) {
			const struct render_scratch_color_image &image = scratch.color[i];
			comp_render_cs_add_squash_view(&d, &begin, &end, &eye, &fov, image.image, image.unorm_view,
			                               &squash);
			const struct xrt_normalized_rect whole = {0.0f, 0.0f, 1.0f, 1.0f};
			const struct render_viewport_data viewport = {i * kPanel, 0, kPanel, kPanel};
			const render_scissor_data_t scissor = viewport;
			// The squasher stores linear light in a float image as it is.
			comp_render_cs_add_target_view(&d, r->scratch_linear ? image.unorm_view : image.srgb_view,
			                               &whole, &viewport, &scissor);
		}

		struct render_compute render = {};
		REQUIRE(render_compute_init(&render, r.get()));
		REQUIRE(render_compute_begin(&render));
		comp_render_cs_dispatch(&render, layers.data(), (uint32_t)layers.size(), &d);
		REQUIRE(render_compute_end(&render));
		VkSubmitInfo submit = {};
		submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		submit.commandBufferCount = 1;
		submit.pCommandBuffers = &r->cmd;
		REQUIRE(vk->vkQueueSubmit(vk->main_queue->queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS);
		REQUIRE(vk->vkQueueWaitIdle(vk->main_queue->queue) == VK_SUCCESS);
		render_compute_fini(&render);

		struct render_buffer buffer = {};
		REQUIRE(render_buffer_init(vk.get(), &buffer, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		                           2 * kPanel * kPanel * 8) == VK_SUCCESS);
		run([&](VkCommandBuffer cmd) {
			VkBufferImageCopy copy = {};
			copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
			copy.imageExtent = {2 * kPanel, kPanel, 1};
			vk->vkCmdCopyImageToBuffer(cmd, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer.buffer, 1,
			                           &copy);
		});
		REQUIRE(render_buffer_map(vk.get(), &buffer) == VK_SUCCESS);
		std::vector<float> out;
		for (uint32_t i = 0; i < 2 * kPanel * kPanel * 4; i++) {
			out.push_back(from_half(((const uint16_t *)buffer.mapped)[i]));
		}
		render_buffer_fini(vk.get(), &buffer);
		return out;
	}
};

//! The share of the values more than @p levels of 255 apart.
double
share_apart(const std::vector<float> &a, const std::vector<float> &b, float levels)
{
	size_t n = 0;
	for (size_t i = 0; i < a.size(); i++) {
		n += std::fabs(a[i] - b[i]) * 255.0f > levels ? 1 : 0;
	}
	return (double)n / (double)a.size();
}

/*!
 * The pixels away from where the bottom layer ends: there the squasher's image is black already when the lens pass
 * filters it, while the direct way keeps the filter inside the layer. As with one layer.
 */
std::vector<float>
without_rim(const std::vector<float> &picture, const std::vector<float> &bottom_layer)
{
	const int w = 2 * kPanel;
	const int h = kPanel;
	auto shown = [&](int x, int y) {
		if (x < 0 || y < 0 || x >= w || y >= h) {
			return false;
		}
		const float *p = &bottom_layer[(size_t)(y * w + x) * 4];
		return p[0] + p[1] + p[2] > 0.0f;
	};
	std::vector<float> out;
	for (int y = 0; y < h; y++) {
		for (int x = 0; x < w; x++) {
			bool rim = false;
			for (int o = -3; o <= 3; o++) {
				rim = rim || !shown(x + o, y) || !shown(x, y + o);
			}
			const float *p = &picture[(size_t)(y * w + x) * 4];
			if (!rim) {
				out.insert(out.end(), p, p + 4);
			}
		}
	}
	return out;
}

float
to_linear(float v)
{
	return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

struct comp_layer
make_layer(struct xrt_swapchain *xsc, const struct xrt_fov &fov, uint32_t flags)
{
	struct comp_layer layer = {};
	layer.sc_array[0] = xsc;
	layer.sc_array[1] = xsc;
	layer.data.type = XRT_LAYER_PROJECTION;
	layer.data.flags = (enum xrt_layer_composition_flags)flags;
	layer.data.color_scale = {1.0f, 1.0f, 1.0f, 1.0f};
	layer.data.view_count = 2;
	for (uint32_t i = 0; i < 2; i++) {
		struct xrt_layer_projection_view_data &v = layer.data.proj.v[i];
		v.sub.norm_rect = {0.0f, 0.0f, 1.0f, 1.0f};
		v.sub.rect.extent = {(int)kSource, (int)kSource};
		v.pose = XRT_POSE_IDENTITY;
		v.fov = fov;
	}
	return layer;
}

} // namespace


TEST_CASE("layer_fast_path_thin_lines")
{
	Bench bench;
	if (!bench.init()) {
		SKIP("No Vulkan device");
	}

	struct render_output_settings settings;
	render_output_settings_get(&settings);
	settings.dither_bits = 0.0f;
	settings.black_level = 0.0f;
	settings.vibrance = 0.0f;
	settings.auto_hdr = false;
	settings.supersample_filter = true;
	render_output_settings_set(&settings);

	const uint32_t blend = XRT_LAYER_COMPOSITION_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
	auto black = [](float, float) { return Pixel{0.0f, 0.0f, 0.0f, 1.0f}; };
	// Upright and diagonal lines one texel wide and single texels, far apart, on nothing. In 1.33 and 1.77 texels a
	// pixel, which are looked over for something to filter in two ways.
	const uint32_t size = GENERATE(kSource, 680u);
	CAPTURE(size);
	auto lines = [size](float u, float v) {
		const int x = (int)(u * size);
		const int y = (int)(v * size);
		const bool lit = y < 200 ? x % 23 == 11 : y < 400 ? (x + y) % 29 == 0 : x % 13 == 0 && y % 13 == 0;
		return lit ? Pixel{1.0f, 1.0f, 1.0f, 1.0f} : Pixel{};
	};
	const struct comp_layer over = make_layer(bench.add_source(lines, size), bench.fov, blend);
	const struct comp_layer under = make_layer(bench.add_source(black), bench.fov, 0);
	const std::vector<float> direct = bench.render({under, over}, true);

	SECTION("are all there, wherever they fall between the pixels")
	{
		// The filter is left out where the layer is empty. Far too little blue to see, but no longer empty.
		auto nowhere_empty = [&](float u, float v) {
			Pixel p = lines(u, v);
			p.b = std::max(p.b, 1.0e-4f);
			return p;
		};
		struct comp_layer probed = over;
		struct comp_layer whole = make_layer(bench.add_source(nowhere_empty, size), bench.fov, blend);
		// Also rolled against the panel, up to where the pixels lie diagonally in the image.
		const float roll = GENERATE(0.0f, 0.1f, 0.4f, (float)M_PI / 4.0f);
		CAPTURE(roll);
		const struct xrt_vec3 axis = {0.0f, 0.0f, 1.0f};
		for (uint32_t i = 0; i < 2; i++) {
			math_quat_from_angle_vector(roll, &axis, &probed.data.proj.v[i].pose.orientation);
			math_quat_from_angle_vector(roll, &axis, &whole.data.proj.v[i].pose.orientation);
		}
		const std::vector<float> a = bench.render({under, probed}, true);
		const std::vector<float> b = bench.render({under, whole}, true);
		// In linear light, as what is left out beside a line is dark.
		float brightest = 0.0f;
		float apart = 0.0f;
		for (size_t i = 0; i < a.size(); i++) {
			brightest = std::max(brightest, i % 4 == 3 ? 0.0f : a[i]);
			apart = std::max(apart, std::fabs(to_linear(a[i]) - to_linear(b[i])));
		}
		CHECK(brightest > 0.7f);
		CHECK(apart < 0.03f);
	}
	SECTION("are as sharp over a layer with fewer pixels, drawn for another view")
	{
		// All of it black: nothing of it may show in how the lines are drawn, also where it does not reach.
		const struct xrt_fov narrow = {-0.5f, 0.6f, 0.4f, -0.55f};
		const struct comp_layer coarse = make_layer(bench.add_source(black, kSource / 4), narrow, 0);
		CHECK(share_apart(direct, bench.render({coarse, over}, true), 0.5f) == 0.0);
	}
}

TEST_CASE("layer_fast_path_two_projection_layers")
{
	Bench bench;
	if (!bench.init()) {
		SKIP("No Vulkan device");
	}

	struct render_output_settings settings;
	render_output_settings_get(&settings);
	settings.dither_bits = 0.0f;
	settings.black_level = 0.0f;
	settings.vibrance = 0.0f;
	settings.supersample_filter = GENERATE(false, true);
	settings.auto_hdr = GENERATE(false, true);
	render_output_settings_set(&settings);
	CAPTURE(settings.supersample_filter, settings.auto_hdr);

	const uint32_t blend = XRT_LAYER_COMPOSITION_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
	const uint32_t straight = blend | XRT_LAYER_COMPOSITION_UNPREMULTIPLIED_ALPHA_BIT;

	std::vector<struct comp_layer> layers;
	layers.push_back(make_layer(bench.add_source(room), bench.fov, 0));

	SECTION("drawn for the same view")
	{
		layers.push_back(make_layer(bench.add_source(overlay_premultiplied), bench.fov, blend));
	}
	SECTION("alpha not multiplied in")
	{
		layers.push_back(make_layer(bench.add_source(overlay), bench.fov, straight));
	}
	SECTION("drawn for another view, a smaller part of its image, upside down")
	{
		const struct xrt_fov narrow = {-0.5f, 0.6f, 0.4f, -0.55f};
		// Only the middle of the image is meant to be seen.
		auto marked = [](float u, float v) {
			const bool inside = u > 0.2f && u < 0.8f && v > 0.1f && v < 0.9f;
			return inside ? overlay_premultiplied((u - 0.2f) / 0.6f, (v - 0.1f) / 0.8f)
			              : Pixel{1.0f, 1.0f, 1.0f, 1.0f};
		};
		struct comp_layer layer = make_layer(bench.add_source(marked), narrow, blend);
		layer.data.flip_y = true;
		const struct xrt_vec3 axis = {0.6f, 0.8f, 0.0f};
		for (uint32_t i = 0; i < 2; i++) {
			math_quat_from_angle_vector(i == 0 ? 0.1f : -0.07f, &axis,
			                            &layer.data.proj.v[i].pose.orientation);
			layer.data.proj.v[i].sub.norm_rect = {0.2f, 0.1f, 0.6f, 0.8f};
		}
		layers.push_back(layer);
	}

	std::vector<float> squashed = bench.render(layers, false);
	std::vector<float> direct = bench.render(layers, true);
	layers.pop_back();
	std::vector<float> without = bench.render(layers, true);
	squashed = without_rim(squashed, without);
	direct = without_rim(direct, without);
	without = without_rim(without, without);
	REQUIRE(direct.size() > (size_t)kPanel * kPanel * 4);

	// The second layer shows, over a good part of the view.
	CHECK(share_apart(direct, without, 8.0f) > 0.1);
	// The same picture, but for the few pixels along the edge of a layer that shows only a part of its image.
	CHECK(share_apart(direct, squashed, 3.0f) < 0.005);
}

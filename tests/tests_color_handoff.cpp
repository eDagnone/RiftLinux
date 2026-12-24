// SPDX-FileCopyrightText: 2026 Ethan Dagnone <ethandagnone@gmail.com>
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief RiftLinux: SteamVR's colour images handed over on the graphics queue, against a stand-in for Vulkan that keeps
 *        track of what is signalled, pending and destroyed, and fails where asked to (no graphics card needed).
 */

#include "catch_amalgamated.hpp"

#include "util/comp_color_handoff.h"
#include "util/comp_high_level_render.h"
#include "util/comp_layer_accum.h"
#include "util/comp_swapchain.h"

#include <fcntl.h>
#include <map>
#include <memory>
#include <set>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t GRAPHICS = 0;
constexpr uint32_t COMPUTE = 1;

struct Barrier
{
	VkCommandBuffer cmd;
	VkImageMemoryBarrier image;
};

//! What the stand-in knows, anew for each test.
struct State
{
	uint64_t next = 100;
	std::set<uint64_t> semaphores, fences;
	std::set<uint64_t> signalled;     //!< Semaphores with a signal nothing has taken.
	std::set<uint64_t> pending;       //!< Semaphores and fences of submits that have not finished.
	std::map<uint64_t, int> imported; //!< Sync files held by semaphores.
	std::vector<Barrier> barriers;
	int submits = 0;
	bool hang = false; //!< Submits do not finish until vkQueueWaitIdle.
	VkResult export_result = VK_SUCCESS;
	VkResult idle_result = VK_SUCCESS;
	bool export_done_already = false; //!< Export gives -1: signalled already.
	int waited_idle = 0;
	int errors = 0; //!< Broken rules.
	bool pool_destroyed = false;
};
State st;

template <typename T>
uint64_t
id(T handle)
{
	return (uint64_t)(uintptr_t)handle;
}

template <typename T>
T
make()
{
	return (T)(uintptr_t)st.next++;
}

void
destroyed(std::set<uint64_t> &all, uint64_t what)
{
	st.errors += all.erase(what) == 1 && st.pending.count(what) == 0 ? 0 : 1;
	auto it = st.imported.find(what);
	if (it != st.imported.end()) {
		close(it->second);
		st.imported.erase(it);
	}
	st.signalled.erase(what);
}

VKAPI_ATTR VkResult VKAPI_CALL
create_pool(VkDevice, const VkCommandPoolCreateInfo *, const VkAllocationCallbacks *, VkCommandPool *out)
{
	*out = make<VkCommandPool>();
	return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL
destroy_pool(VkDevice, VkCommandPool, const VkAllocationCallbacks *)
{
	st.errors += st.pending.empty() ? 0 : 1;
	st.pool_destroyed = true;
}
VKAPI_ATTR VkResult VKAPI_CALL
allocate(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *out)
{
	*out = make<VkCommandBuffer>();
	return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL
free_buffers(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer *)
{}
VKAPI_ATTR VkResult VKAPI_CALL
begin(VkCommandBuffer, const VkCommandBufferBeginInfo *)
{
	return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
end(VkCommandBuffer)
{
	return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
create_semaphore(VkDevice, const VkSemaphoreCreateInfo *, const VkAllocationCallbacks *, VkSemaphore *out)
{
	*out = make<VkSemaphore>();
	st.semaphores.insert(id(*out));
	return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL
destroy_semaphore(VkDevice, VkSemaphore semaphore, const VkAllocationCallbacks *)
{
	destroyed(st.semaphores, id(semaphore));
}
VKAPI_ATTR VkResult VKAPI_CALL
create_fence(VkDevice, const VkFenceCreateInfo *, const VkAllocationCallbacks *, VkFence *out)
{
	*out = make<VkFence>();
	st.fences.insert(id(*out));
	return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL
destroy_fence(VkDevice, VkFence fence, const VkAllocationCallbacks *)
{
	destroyed(st.fences, id(fence));
}
VKAPI_ATTR VkResult VKAPI_CALL
reset_fences(VkDevice, uint32_t, const VkFence *fences)
{
	st.errors += st.pending.count(id(fences[0])) == 0 ? 0 : 1;
	return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
wait_fences(VkDevice, uint32_t, const VkFence *fences, VkBool32, uint64_t)
{
	return st.pending.count(id(fences[0])) != 0 ? VK_TIMEOUT : VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
import_fd(VkDevice, const VkImportSemaphoreFdInfoKHR *info)
{
	st.imported[id(info->semaphore)] = info->fd;
	return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
submit(VkQueue, uint32_t count, const VkSubmitInfo *infos, VkFence fence)
{
	st.submits++;
	for (uint32_t i = 0; i < count; i++) {
		for (uint32_t s = 0; s < infos[i].waitSemaphoreCount; s++) {
			const uint64_t semaphore = id(infos[i].pWaitSemaphores[s]);
			auto it = st.imported.find(semaphore);
			if (it == st.imported.end()) {
				st.errors++; // Nothing would ever signal it.
				continue;
			}
			close(it->second);
			st.imported.erase(it);
			if (st.hang) {
				st.pending.insert(semaphore);
			}
		}
		for (uint32_t s = 0; s < infos[i].signalSemaphoreCount; s++) {
			const uint64_t semaphore = id(infos[i].pSignalSemaphores[s]);
			st.errors += st.signalled.insert(semaphore).second ? 0 : 1; // Signalled twice.
			if (st.hang) {
				st.pending.insert(semaphore);
			}
		}
	}
	if (st.hang) {
		st.pending.insert(id(fence));
	}
	return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
export_fd(VkDevice, const VkSemaphoreGetFdInfoKHR *info, int *out)
{
	if (st.export_result != VK_SUCCESS) {
		return st.export_result;
	}
	st.signalled.erase(id(info->semaphore));
	*out = st.export_done_already ? -1 : open("/dev/null", O_RDONLY | O_CLOEXEC);
	return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
queue_idle(VkQueue)
{
	st.waited_idle++;
	if (st.idle_result == VK_SUCCESS || st.idle_result == VK_ERROR_DEVICE_LOST) {
		st.pending.clear();
	}
	return st.idle_result;
}
VKAPI_ATTR void VKAPI_CALL
pipeline_barrier(VkCommandBuffer cmd,
                 VkPipelineStageFlags,
                 VkPipelineStageFlags,
                 VkDependencyFlags,
                 uint32_t,
                 const VkMemoryBarrier *,
                 uint32_t,
                 const VkBufferMemoryBarrier *,
                 uint32_t count,
                 const VkImageMemoryBarrier *images)
{
	for (uint32_t i = 0; i < count; i++) {
		st.barriers.push_back({cmd, images[i]});
	}
}

int
open_files()
{
	int n = 0;
	for (int fd = 0; fd < 1024; fd++) {
		n += fcntl(fd, F_GETFD) >= 0 ? 1 : 0;
	}
	return n;
}

struct Fixture
{
	std::unique_ptr<vk_bundle> bundle = std::make_unique<vk_bundle>();
	vk_bundle *vk = bundle.get();
	comp_color_handoff cch = {};
	VkImage images[3] = {(VkImage)(uintptr_t)1, (VkImage)(uintptr_t)2, (VkImage)(uintptr_t)3};
	int files_before = open_files();

	explicit Fixture(uint32_t compute_family = COMPUTE)
	{
		st = State{};
		vk->log_level = U_LOGGING_ERROR;
		vk->external.binary_semaphore_sync_fd = true;
		vk->graphics_queue = &vk->queues[0];
		vk->main_queue = &vk->queues[1];
		vk->graphics_queue->family_index = GRAPHICS;
		vk->main_queue->family_index = compute_family;
		os_mutex_init(&vk->queues[0].mutex);
		os_mutex_init(&vk->queues[1].mutex);
		vk->vkCreateCommandPool = create_pool;
		vk->vkDestroyCommandPool = destroy_pool;
		vk->vkAllocateCommandBuffers = allocate;
		vk->vkFreeCommandBuffers = free_buffers;
		vk->vkBeginCommandBuffer = begin;
		vk->vkEndCommandBuffer = end;
		vk->vkCreateSemaphore = create_semaphore;
		vk->vkDestroySemaphore = destroy_semaphore;
		vk->vkCreateFence = create_fence;
		vk->vkDestroyFence = destroy_fence;
		vk->vkResetFences = reset_fences;
		vk->vkWaitForFences = wait_fences;
		vk->vkImportSemaphoreFdKHR = import_fd;
		vk->vkGetSemaphoreFdKHR = export_fd;
		vk->vkQueueSubmit = submit;
		vk->vkQueueWaitIdle = queue_idle;
		vk->vkCmdPipelineBarrier = pipeline_barrier;
		REQUIRE(comp_color_handoff_init(&cch, vk) == VK_SUCCESS);
	}

	int
	hand_over()
	{
		return comp_color_handoff_submit(&cch, images, 1, open("/dev/null", O_RDONLY | O_CLOEXEC));
	}
};

} // namespace

TEST_CASE("color_handoff: new images go to the graphics queue in the layout SteamVR draws in")
{
	const uint32_t compute_family = GENERATE(COMPUTE, GRAPHICS);
	Fixture f{compute_family};
	vk_cmd_pool from = {};
	REQUIRE(vk_cmd_pool_init_for_queue(f.vk, &from, 0, f.vk->main_queue) == VK_SUCCESS);
	REQUIRE(comp_color_handoff_prepare(&f.cch, &from, f.images, 3) == VK_SUCCESS);

	// The two halves of a transfer, each on its queue; one plain barrier within a family.
	const size_t halves = compute_family == GRAPHICS ? 1 : 2;
	REQUIRE(st.submits == (int)halves);
	REQUIRE(st.barriers.size() == 3 * halves);
	for (size_t i = 0; i < st.barriers.size(); i++) {
		const VkImageMemoryBarrier &b = st.barriers[i].image;
		CHECK(b.image == f.images[i % 3]);
		CHECK(b.oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		CHECK(b.newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
		CHECK(b.srcQueueFamilyIndex == (halves == 2 ? COMPUTE : VK_QUEUE_FAMILY_IGNORED));
		CHECK(b.dstQueueFamilyIndex == (halves == 2 ? GRAPHICS : VK_QUEUE_FAMILY_IGNORED));
	}
	vk_cmd_pool_destroy(f.vk, &from);
	comp_color_handoff_fini(&f.cch);
	CHECK(st.errors == 0);
}

TEST_CASE("color_handoff: the compositor acquires what the graphics queue released, once")
{
	Fixture f;
	const int fd = f.hand_over();
	REQUIRE(fd >= 0);
	close(fd);
	REQUIRE(st.barriers.size() == 1);
	const VkImageMemoryBarrier released = st.barriers[0].image;
	CHECK(released.srcQueueFamilyIndex == GRAPHICS);
	CHECK(released.dstQueueFamilyIndex == COMPUTE);

	auto sc = std::make_unique<struct comp_swapchain>();
	sc->vk = f.vk;
	sc->vkic.image_count = 3;
	sc->vkic.images[0].handle = f.images[0];
	auto layers = std::make_unique<comp_layer[]>(1);
	layers[0].data.type = XRT_LAYER_PROJECTION;
	layers[0].sc_array[0] = layers[0].sc_array[1] = &sc->base.base;

	st.barriers.clear();
	chl_steamvr_color_handoff(f.vk, VK_NULL_HANDLE, layers.get(), 1, true);
	CHECK(st.barriers.empty()); // Any other swapchain.

	comp_swapchain_enable_color_acquire(sc.get());
	comp_swapchain_color_handed_over(sc.get(), 0);
	chl_steamvr_color_handoff(f.vk, VK_NULL_HANDLE, layers.get(), 1, true);
	REQUIRE(st.barriers.size() == 1); // Both eyes show the image.
	const VkImageMemoryBarrier acquired = st.barriers[0].image;
	CHECK(acquired.image == released.image);
	CHECK(acquired.oldLayout == released.oldLayout);
	CHECK(acquired.newLayout == released.newLayout);
	CHECK(acquired.srcQueueFamilyIndex == released.srcQueueFamilyIndex);
	CHECK(acquired.dstQueueFamilyIndex == released.dstQueueFamilyIndex);

	// The same frame shown again, and nothing to restore after any.
	chl_steamvr_color_handoff(f.vk, VK_NULL_HANDLE, layers.get(), 1, false);
	chl_steamvr_color_handoff(f.vk, VK_NULL_HANDLE, layers.get(), 1, true);
	CHECK(st.barriers.size() == 1);

	comp_color_handoff_fini(&f.cch);
	CHECK(st.errors == 0);
}

TEST_CASE("color_handoff: a failed export does not leave a signalled semaphore for the next use")
{
	Fixture f;
	const VkResult failure = GENERATE(VK_ERROR_TOO_MANY_OBJECTS, VK_ERROR_OUT_OF_HOST_MEMORY);
	for (int i = 0; i < 20; i++) {
		st.export_result = i % 3 == 0 ? failure : VK_SUCCESS;
		st.export_done_already = i % 5 == 0;
		const int fd = f.hand_over();
		CHECK((fd >= 0) == (st.export_result == VK_SUCCESS));
		if (fd >= 0) {
			close(fd);
		}
	}
	CHECK(st.errors == 0);
	comp_color_handoff_fini(&f.cch);
	CHECK(st.errors == 0);
	CHECK(st.semaphores.empty());
	CHECK(st.fences.empty());
	CHECK(open_files() == f.files_before);
}

TEST_CASE("color_handoff: nothing is destroyed while the graphics card may still use it")
{
	Fixture f;
	st.hang = true;
	const int fd = f.hand_over();
	REQUIRE(fd >= 0);
	close(fd);
	REQUIRE_FALSE(st.pending.empty());

	SECTION("it takes long")
	{
		CHECK(comp_color_handoff_wait_idle(&f.cch));
		CHECK(st.waited_idle == 1);
		comp_color_handoff_fini(&f.cch);
		CHECK(st.pool_destroyed);
		CHECK(st.semaphores.empty());
	}
	SECTION("the device is lost")
	{
		st.idle_result = VK_ERROR_DEVICE_LOST;
		comp_color_handoff_fini(&f.cch);
		CHECK(st.pool_destroyed);
		CHECK(st.semaphores.empty());
	}
	SECTION("it cannot be known")
	{
		st.idle_result = VK_ERROR_OUT_OF_HOST_MEMORY;
		CHECK_FALSE(comp_color_handoff_wait_idle(&f.cch));
		comp_color_handoff_fini(&f.cch);
		CHECK_FALSE(st.pool_destroyed);
		CHECK_FALSE(st.semaphores.empty());
	}
	CHECK(st.errors == 0);
}

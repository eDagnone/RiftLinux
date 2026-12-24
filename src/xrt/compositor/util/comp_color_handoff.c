// SPDX-FileCopyrightText: 2026 Ethan Dagnone <ethandagnone@gmail.com>
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  SteamVR's colour images made readable on RADV, on the graphics queue, ahead of the compositor's frame.
 * @ingroup comp_util
 */

#include "util/u_misc.h"
#include "util/u_time.h"

#include "comp_color_handoff.h"

#include <assert.h>
#include <fcntl.h>
#include <unistd.h>

// A frame of the application takes tens of milliseconds at worst; this long means the graphics card hangs.
#define WAIT_NS (U_TIME_1S_IN_NS)


static bool
slot_wait(struct comp_color_handoff *cch, uint32_t index)
{
	struct vk_bundle *vk = cch->vk;
	if (!cch->slots[index].busy) {
		return true;
	}
	VkResult ret = vk->vkWaitForFences(vk->device, 1, &cch->slots[index].fence, VK_TRUE, WAIT_NS);
	if (ret != VK_SUCCESS) {
		VK_ERROR(vk, "Colour handoff did not finish: %s", vk_result_string(ret));
		return false;
	}
	cch->slots[index].busy = false;
	return true;
}

static VkResult
create_readable_semaphore(struct vk_bundle *vk, VkSemaphore *out_semaphore)
{
	VkExportSemaphoreCreateInfo export_info = {
	    .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
	    .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
	};
	VkSemaphoreCreateInfo info = {
	    .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
	    .pNext = &export_info,
	};
	return vk->vkCreateSemaphore(vk->device, &info, NULL, out_semaphore);
}

/*!
 * A finished slot's semaphore that is still signalled, nothing having taken the signal, must not be signalled again.
 */
static VkResult
slot_renew_semaphore(struct comp_color_handoff *cch, uint32_t index)
{
	struct vk_bundle *vk = cch->vk;
	if (!cch->slots[index].readable_used_up) {
		return VK_SUCCESS;
	}
	VkSemaphore fresh = VK_NULL_HANDLE;
	VkResult ret = create_readable_semaphore(vk, &fresh);
	VK_CHK_AND_RET(ret, "vkCreateSemaphore");
	vk->vkDestroySemaphore(vk->device, cch->slots[index].readable, NULL);
	cch->slots[index].readable = fresh;
	cch->slots[index].readable_used_up = false;
	return VK_SUCCESS;
}

/*!
 * One barrier for all images, from one use to the next; between queue families it is one half of the transfer, the
 * other is recorded on the other queue.
 */
static void
cmd_barrier(struct vk_bundle *vk,
            VkCommandBuffer cmd,
            const VkImage *images,
            uint32_t image_count,
            const VkImageMemoryBarrier *like)
{
	VkImageMemoryBarrier barriers[COMP_COLOR_HANDOFF_MAX_IMAGES];
	assert(image_count <= COMP_COLOR_HANDOFF_MAX_IMAGES);
	for (uint32_t i = 0; i < image_count; i++) {
		barriers[i] = *like;
		barriers[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
		barriers[i].image = images[i];
		barriers[i].subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
		if (like->srcQueueFamilyIndex == like->dstQueueFamilyIndex) {
			barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		}
	}
	vk->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
	                         NULL, 0, NULL, image_count, barriers);
}

static VkResult
record(struct comp_color_handoff *cch, VkCommandBuffer cmd, const VkImage *images, uint32_t image_count)
{
	struct vk_bundle *vk = cch->vk;
	VkCommandBufferBeginInfo begin_info = {
	    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	VkResult ret = vk->vkBeginCommandBuffer(cmd, &begin_info);
	VK_CHK_AND_RET(ret, "vkBeginCommandBuffer");
	// SteamVR gives no matching queue family release, so none is acquired from it: as in chl_steamvr_color_handoff.
	const VkImageMemoryBarrier readable = {
	    .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
	    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT, // Of no effect when released to another family.
	    .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
	    .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	    .srcQueueFamilyIndex = vk->graphics_queue->family_index,
	    .dstQueueFamilyIndex = vk->main_queue->family_index,
	};
	cmd_barrier(vk, cmd, images, image_count, &readable);
	ret = vk->vkEndCommandBuffer(cmd);
	VK_CHK_AND_RET(ret, "vkEndCommandBuffer");
	return VK_SUCCESS;
}

//! One barrier for all images, submitted by itself and waited for.
static VkResult
submit_barrier_and_wait(struct vk_bundle *vk,
                        struct vk_cmd_pool *pool,
                        const VkImage *images,
                        uint32_t image_count,
                        const VkImageMemoryBarrier *like)
{
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	vk_cmd_pool_lock(pool);
	VkResult ret = vk_cmd_pool_create_and_begin_cmd_buffer_locked(vk, pool, 0, &cmd);
	if (ret == VK_SUCCESS) {
		cmd_barrier(vk, cmd, images, image_count, like);
		ret = vk_cmd_pool_end_submit_wait_and_free_cmd_buffer_locked(vk, pool, cmd);
	}
	vk_cmd_pool_unlock(pool);
	return ret;
}


/*
 *
 * 'Exported' functions.
 *
 */

VkResult
comp_color_handoff_init(struct comp_color_handoff *cch, struct vk_bundle *vk)
{
	U_ZERO(cch);
	if (!vk->external.binary_semaphore_sync_fd) {
		VK_ERROR(vk, "Colour handoff needs semaphores that import and export sync files");
		return VK_ERROR_EXTENSION_NOT_PRESENT;
	}
	VkResult ret = vk_cmd_pool_init_for_queue(vk, &cch->pool, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
	                                          vk->graphics_queue);
	VK_CHK_AND_RET(ret, "vk_cmd_pool_init_for_queue");
	cch->vk = vk;

	VkSemaphoreCreateInfo drawn_info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
	VkFenceCreateInfo fence_info = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	vk_cmd_pool_lock(&cch->pool);
	for (uint32_t i = 0; i < COMP_COLOR_HANDOFF_SLOTS && ret == VK_SUCCESS; i++) {
		ret = vk_cmd_pool_create_cmd_buffer_locked(vk, &cch->pool, &cch->slots[i].cmd);
		if (ret == VK_SUCCESS) {
			ret = vk->vkCreateSemaphore(vk->device, &drawn_info, NULL, &cch->slots[i].drawn);
		}
		if (ret == VK_SUCCESS) {
			ret = create_readable_semaphore(vk, &cch->slots[i].readable);
		}
		if (ret == VK_SUCCESS) {
			ret = vk->vkCreateFence(vk->device, &fence_info, NULL, &cch->slots[i].fence);
		}
	}
	vk_cmd_pool_unlock(&cch->pool);
	if (ret != VK_SUCCESS) {
		VK_ERROR(vk, "Colour handoff: %s", vk_result_string(ret));
		comp_color_handoff_fini(cch);
	}
	return ret;
}

VkResult
comp_color_handoff_prepare(struct comp_color_handoff *cch,
                           struct vk_cmd_pool *from,
                           const VkImage *images,
                           uint32_t image_count)
{
	struct vk_bundle *vk = cch->vk;
	const VkImageMemoryBarrier drawable = {
	    .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
	    .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
	    .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	    .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
	    .srcQueueFamilyIndex = from->queue->family_index,
	    .dstQueueFamilyIndex = vk->graphics_queue->family_index,
	};
	VkResult ret = VK_SUCCESS;
	if (drawable.srcQueueFamilyIndex != drawable.dstQueueFamilyIndex) {
		// Released there, with an access that queue knows, and acquired here.
		VkImageMemoryBarrier release = drawable;
		release.dstAccessMask = 0;
		ret = submit_barrier_and_wait(vk, from, images, image_count, &release);
		VK_CHK_AND_RET(ret, "Colour handoff: release of new images");
	}
	ret = submit_barrier_and_wait(vk, &cch->pool, images, image_count, &drawable);
	VK_CHK_AND_RET(ret, "Colour handoff: new images");
	return VK_SUCCESS;
}

int
comp_color_handoff_submit(struct comp_color_handoff *cch, const VkImage *images, uint32_t image_count, int drawn_fd)
{
	struct vk_bundle *vk = cch->vk;
	const uint32_t index = cch->next;
	assert(image_count <= COMP_COLOR_HANDOFF_MAX_IMAGES);

	VkResult ret = VK_TIMEOUT;
	if (!slot_wait(cch, index)) {
		goto err_fd;
	}
	ret = slot_renew_semaphore(cch, index);
	if (ret != VK_SUCCESS) {
		goto err_fd;
	}

	vk_cmd_pool_lock(&cch->pool);
	ret = record(cch, cch->slots[index].cmd, images, image_count);
	vk_cmd_pool_unlock(&cch->pool);
	if (ret != VK_SUCCESS) {
		goto err_fd;
	}

	// See below: signalled when the handoff is done, as the handoff waits for it.
	int spare_fd = fcntl(drawn_fd, F_DUPFD_CLOEXEC, 0);

	// Sync files are always imported temporarily: the semaphore is as new once it was waited for.
	VkImportSemaphoreFdInfoKHR import_info = {
	    .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
	    .semaphore = cch->slots[index].drawn,
	    .flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
	    .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
	    .fd = drawn_fd,
	};
	ret = vk->vkImportSemaphoreFdKHR(vk->device, &import_info);
	if (ret != VK_SUCCESS) {
		goto err_spare;
	}
	// The semaphore's now.
	drawn_fd = -1;

	ret = vk->vkResetFences(vk->device, 1, &cch->slots[index].fence);
	if (ret != VK_SUCCESS) {
		goto err_spare;
	}

	const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
	VkSubmitInfo submit_info = {
	    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	    .waitSemaphoreCount = 1,
	    .pWaitSemaphores = &cch->slots[index].drawn,
	    .pWaitDstStageMask = &wait_stage,
	    .commandBufferCount = 1,
	    .pCommandBuffers = &cch->slots[index].cmd,
	    .signalSemaphoreCount = 1,
	    .pSignalSemaphores = &cch->slots[index].readable,
	};
	vk_queue_lock(vk->graphics_queue);
	ret = vk->vkQueueSubmit(vk->graphics_queue->queue, 1, &submit_info, cch->slots[index].fence);
	vk_queue_unlock(vk->graphics_queue);
	if (ret != VK_SUCCESS) {
		goto err_spare;
	}
	cch->slots[index].busy = true;
	cch->next = (index + 1) % COMP_COLOR_HANDOFF_SLOTS;

	// Exporting a sync file takes the semaphore's signal with it: unsignalled for its next use.
	VkSemaphoreGetFdInfoKHR get_info = {
	    .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
	    .semaphore = cch->slots[index].readable,
	    .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
	};
	int readable_fd = -1;
	ret = vk->vkGetSemaphoreFdKHR(vk->device, &get_info, &readable_fd);
	if (ret != VK_SUCCESS) {
		cch->slots[index].readable_used_up = true;
		goto err_spare;
	}
	if (readable_fd < 0) {
		// Vulkan's way of saying it is done already. The caller wants a sync file: one that signalled before
		// that.
		if (!slot_wait(cch, index)) {
			ret = VK_TIMEOUT;
			goto err_spare;
		}
		return spare_fd;
	}
	if (spare_fd >= 0) {
		close(spare_fd);
	}
	return readable_fd;

err_spare:
	if (spare_fd >= 0) {
		close(spare_fd);
	}
err_fd:
	VK_ERROR(vk, "Colour handoff failed: %s", vk_result_string(ret));
	if (drawn_fd >= 0) {
		close(drawn_fd);
	}
	return -1;
}

bool
comp_color_handoff_wait_idle(struct comp_color_handoff *cch)
{
	struct vk_bundle *vk = cch->vk;
	bool idle = true;
	for (uint32_t i = 0; vk != NULL && i < COMP_COLOR_HANDOFF_SLOTS; i++) {
		idle = slot_wait(cch, i) && idle;
	}
	if (idle) {
		return true;
	}

	// Not done after a second: time alone does not make it safe. The kernel ends work that hangs, and the fences it
	// waits for, sooner or later; a lost device counts as done.
	vk_queue_lock(vk->graphics_queue);
	VkResult ret = vk->vkQueueWaitIdle(vk->graphics_queue->queue);
	vk_queue_unlock(vk->graphics_queue);
	if (ret != VK_SUCCESS && ret != VK_ERROR_DEVICE_LOST) {
		VK_ERROR(vk, "vkQueueWaitIdle: %s", vk_result_string(ret));
		return false;
	}
	for (uint32_t i = 0; i < COMP_COLOR_HANDOFF_SLOTS; i++) {
		cch->slots[i].busy = false;
	}
	return true;
}

void
comp_color_handoff_fini(struct comp_color_handoff *cch)
{
	struct vk_bundle *vk = cch->vk;
	if (vk == NULL) {
		return;
	}
	if (!comp_color_handoff_wait_idle(cch)) {
		VK_ERROR(vk, "Colour handoff still in use by the graphics card, not freed");
		U_ZERO(cch);
		return;
	}
	for (uint32_t i = 0; i < COMP_COLOR_HANDOFF_SLOTS; i++) {
		vk->vkDestroyFence(vk->device, cch->slots[i].fence, NULL);
		vk->vkDestroySemaphore(vk->device, cch->slots[i].readable, NULL);
		vk->vkDestroySemaphore(vk->device, cch->slots[i].drawn, NULL);
	}
	// The command buffers go with it.
	vk_cmd_pool_destroy(vk, &cch->pool);
	U_ZERO(cch);
}

// SPDX-FileCopyrightText: 2026 Ethan Dagnone <ethandagnone@gmail.com>
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  SteamVR's colour images made readable on RADV, on the graphics queue, ahead of the compositor's frame.
 * @ingroup comp_util
 */

#pragma once

#include "vk/vk_helpers.h"
#include "vk/vk_cmd_pool.h"

#ifdef __cplusplus
extern "C" {
#endif


//! Frames whose handoff may be on its way at once. SteamVR has three images a set.
#define COMP_COLOR_HANDOFF_SLOTS 4

//! A frame's images at most: both eyes of every layer.
#define COMP_COLOR_HANDOFF_MAX_IMAGES (XRT_MAX_LAYERS * 2)

/*!
 * SteamVR's compositor leaves its images in COLOR_ATTACHMENT_OPTIMAL, possibly fast-cleared, and RADV can only resolve
 * a fast clear on the graphics queue. The rest of the compositor does not need that queue, and is better off without:
 * the application fills it, and work queued behind the application's misses the refresh whatever it takes itself.
 *
 * So only this small job goes there, as soon as SteamVR hands a frame over, and the compositor reads the images on its
 * compute queue once it is done. When the application holds the graphics queue up, SteamVR's frame comes late and the
 * compositor shows the one before again, turned with the head, at the full refresh rate.
 *
 * Who has an image, and in which layout:
 * - A new one is brought from the compositor's queue and SHADER_READ_ONLY_OPTIMAL, as its import leaves it, to the
 *   graphics queue and COLOR_ATTACHMENT_OPTIMAL, for SteamVR to draw into (@ref comp_color_handoff_prepare).
 * - A frame's handoff makes it readable and releases it to the compositor's queue family. The compositor acquires it in
 *   the first frame that reads it (@ref comp_swapchain_color_handed_over).
 * - Nothing brings it back: SteamVR draws it anew, what it held is not needed, and SteamVR, another process, neither
 *   takes it from us nor gives it to us in Vulkan's terms. So each handoff starts from COLOR_ATTACHMENT_OPTIMAL. When
 *   SteamVR shows an image again without having drawn it, that is not the layout we left; for RADV, the only driver
 *   this is used with, reading does not change an image, and there is then nothing left to resolve.
 *
 * Not thread safe.
 */
struct comp_color_handoff
{
	struct vk_bundle *vk;
	struct vk_cmd_pool pool;

	struct
	{
		VkCommandBuffer cmd;
		VkFence fence;
		//! The producer's fence, imported anew for each use.
		VkSemaphore drawn;
		//! Signalled when the images can be read, exported after each submit.
		VkSemaphore readable;
		//! Submitted and not known to have finished.
		bool busy;
		//! The signal of @ref readable was not taken by an export: it needs a new semaphore for its next use.
		bool readable_used_up;
	} slots[COMP_COLOR_HANDOFF_SLOTS];
	uint32_t next;
};

/*!
 * Whether the handoff can and should go to the graphics queue separately: the compositor's own queue is another.
 */
static inline bool
comp_color_handoff_is_separate(struct vk_bundle *vk)
{
	return vk->graphics_queue != NULL && vk->graphics_queue != vk->main_queue;
}

VkResult
comp_color_handoff_init(struct comp_color_handoff *cch, struct vk_bundle *vk);

/*!
 * Makes new images, just imported, ready for SteamVR to draw into, before it gets them. Waits until that is done.
 *
 * @param from A pool for the queue family the images are with, the compositor's.
 */
VkResult
comp_color_handoff_prepare(struct comp_color_handoff *cch,
                           struct vk_cmd_pool *from,
                           const VkImage *images,
                           uint32_t image_count);

/*!
 * Makes @p images readable once @p drawn_fd (a sync file, always taken over) has signalled, and releases them to the
 * compositor's queue family.
 *
 * @return A sync file that signals when they are, -1 if that failed: the images must not be read then.
 */
int
comp_color_handoff_submit(struct comp_color_handoff *cch, const VkImage *images, uint32_t image_count, int drawn_fd);

/*!
 * Waits until no image is in use here any more, before images are destroyed: as long as it takes.
 *
 * @return false if that cannot be known: what the handoff uses must not be destroyed then.
 */
bool
comp_color_handoff_wait_idle(struct comp_color_handoff *cch);

void
comp_color_handoff_fini(struct comp_color_handoff *cch);


#ifdef __cplusplus
}
#endif

// SPDX-FileCopyrightText: 2026 Ethan Dagnone <ethandagnone@gmail.com>
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief How fine the supersample filter may be without costing refreshes (RiftLinux).
 *
 * The filter (distortion.comp) is most of the compositor's GPU work. Where a graphics card has no room for it next to
 * the application's own work, frames miss their refresh, and a frame that misses waits a whole one more: half the
 * frame rate. A softer picture is the smaller evil, so the filter takes fewer samples then, and more again once they
 * fit. Frames are late for other reasons too (a busy processor, the application filling the queue). They only count
 * where the frame was too long to be sure of its refresh and the filter is a good part of that, so a graphics card
 * that is quick with the filter keeps it. What still counts wrongly is made good by trying the finer level again.
 *
 * @ingroup aux_util
 */

#pragma once

#include "xrt/xrt_defines.h"



#ifdef __cplusplus
extern "C" {
#endif

//! The levels, finest first: the most samples per axis for green, red and blue take 4 at most. 0: no filter.
#define U_FILTER_GOVERNOR_LEVELS 4

//! Frames looked at together.
#define U_FILTER_GOVERNOR_WINDOW 180
//! Frames left out after a change and at the start: the pacer first has to learn how long frames take now.
#define U_FILTER_GOVERNOR_SETTLE 180
//! This many too long frames missing their refresh in one window: a level down. 2 % of them.
#define U_FILTER_GOVERNOR_MISSES 4
//! This many (half the frame rate): not waiting for the window to fill.
#define U_FILTER_GOVERNOR_MISSES_MANY 45
//! Windows in a row in which the next level would have fitted before it is tried; doubled when it then did not.
#define U_FILTER_GOVERNOR_UP_WINDOWS 5
#define U_FILTER_GOVERNOR_UP_WINDOWS_MAX 160
//! Windows in a row without misses before the next level is tried though it may not fit: a minute. Doubled when it then
//! did not, up to about a quarter of an hour.
#define U_FILTER_GOVERNOR_PROBE_WINDOWS 30
#define U_FILTER_GOVERNOR_PROBE_WINDOWS_MAX 480
//! The filter has to take more than this part of a refresh (1.4 ms) for frames to be too long because of it.
#define U_FILTER_GOVERNOR_WORTH 8

struct u_filter_governor
{
	uint32_t level; //!< 0: the finest.

	uint32_t settle;  //!< Frames still to leave out.
	bool started;     //!< The first settling was set.
	uint32_t count;   //!< Frames in this window.
	uint32_t missed;  //!< Of them, too long and shown late.
	uint32_t no_room; //!< Of them, those the next finer level would not have fitted in.
	uint32_t no_way;  //!< Of them, those it would not have fitted in at all.

	uint32_t up_seen;    //!< Windows in a row with room for the next finer level.
	uint32_t up_wait;    //!< How many it takes.
	uint32_t calm;       //!< Windows in a row without misses in which it might fit.
	uint32_t probe_wait; //!< How many it takes.
	bool tried;          //!< The last change was up: did it hold?
	uint32_t held;       //!< Windows since then.
};

static inline float
u_filter_governor_taps(uint32_t level)
{
	static const float taps[U_FILTER_GOVERNOR_LEVELS] = {7.0f, 5.0f, 4.0f, 0.0f};
	return taps[level < U_FILTER_GOVERNOR_LEVELS ? level : U_FILTER_GOVERNOR_LEVELS - 1];
}

/*!
 * The lens pass's cost at a level, relative to the others (samples a pixel; the pass without the filter measured as 11
 * of them on an RX 580).
 */
static inline float
u_filter_governor_cost(uint32_t level)
{
	const float t = u_filter_governor_taps(level);
	return t > 0.0f ? t * t + 2.0f * 4.0f * 4.0f : 11.0f;
}

/*!
 * One frame, after it was shown.
 *
 * @param frame_ns  From the compositor's start on it to the end of its GPU work.
 * @param lens_ns   The lens pass in that.
 * @param period_ns The display's refresh.
 * @param late      Shown a refresh or more later than planned.
 * @return true when the level changed.
 */
static inline bool
u_filter_governor_frame(struct u_filter_governor *g, int64_t frame_ns, int64_t lens_ns, int64_t period_ns, bool late)
{
	// The pacer gives a frame at most 7/8 of a refresh. It learns to end up to 4 ms before the refresh (its
	// margin): a frame that leaves less can miss for being too long. At 2.5 ms before it, hardly any does.
	const int64_t most_ns = period_ns * 7 / 8;
	const int64_t safe_ns = most_ns - 4000000;
	const int64_t good_ns = most_ns - 2500000;

	if (!g->started) {
		g->started = true;
		g->settle = U_FILTER_GOVERNOR_SETTLE;
		g->up_wait = U_FILTER_GOVERNOR_UP_WINDOWS;
		g->probe_wait = U_FILTER_GOVERNOR_PROBE_WINDOWS;
	}
	if (g->settle > 0) {
		g->settle--;
		return false;
	}

	g->count++;
	// What the filter takes on this graphics card, at the next finer level where there is one: with little or no
	// filter left, misses still have to count against going back to it.
	const float per_ns = (float)lens_ns / u_filter_governor_cost(g->level);
	const float extra = u_filter_governor_cost(g->level > 0 ? g->level - 1 : 0) -
	                    u_filter_governor_cost(U_FILTER_GOVERNOR_LEVELS - 1);
	const int64_t filter_ns = (int64_t)(per_ns * extra);
	if (late && frame_ns > safe_ns && filter_ns > period_ns / U_FILTER_GOVERNOR_WORTH) {
		g->missed++;
	}
	if (g->level > 0) {
		const float more = u_filter_governor_cost(g->level - 1) / u_filter_governor_cost(g->level) - 1.0f;
		const int64_t finer_ns = frame_ns + (int64_t)((float)lens_ns * more);
		g->no_room += finer_ns > good_ns ? 1 : 0;
		g->no_way += finer_ns > most_ns ? 1 : 0;
	}
	if (g->count < U_FILTER_GOVERNOR_WINDOW && g->missed < U_FILTER_GOVERNOR_MISSES_MANY) {
		return false;
	}

	const bool down = g->missed >= U_FILTER_GOVERNOR_MISSES;
	const bool calm = g->level > 0 && g->missed <= 1;
	const bool room = calm && g->no_room <= g->count / 20;
	const bool maybe = calm && g->no_way <= g->count / 20;
	g->count = 0;
	g->missed = 0;
	g->no_room = 0;
	g->no_way = 0;

	if (down) {
		g->up_seen = 0;
		g->calm = 0;
		if (g->level + 1 >= U_FILTER_GOVERNOR_LEVELS) {
			return false;
		}
		if (g->tried) {
			// The step up did not hold: wait longer before the next.
			g->up_wait = g->up_wait * 2 < U_FILTER_GOVERNOR_UP_WINDOWS_MAX
			                 ? g->up_wait * 2
			                 : U_FILTER_GOVERNOR_UP_WINDOWS_MAX;
			g->probe_wait = g->probe_wait * 2 < U_FILTER_GOVERNOR_PROBE_WINDOWS_MAX
			                    ? g->probe_wait * 2
			                    : U_FILTER_GOVERNOR_PROBE_WINDOWS_MAX;
			g->tried = false;
		}
		g->level++;
		g->settle = U_FILTER_GOVERNOR_SETTLE / 2;
		return true;
	}

	if (g->tried && ++g->held >= 30) {
		g->tried = false;
		g->up_wait = U_FILTER_GOVERNOR_UP_WINDOWS;
		g->probe_wait = U_FILTER_GOVERNOR_PROBE_WINDOWS;
	}
	g->up_seen = room ? g->up_seen + 1 : 0;
	g->calm = maybe ? g->calm + 1 : 0;
	if (g->up_seen < g->up_wait && g->calm < g->probe_wait) {
		return false;
	}
	g->up_seen = 0;
	g->calm = 0;
	g->level--;
	g->tried = true;
	g->held = 0;
	g->settle = U_FILTER_GOVERNOR_SETTLE / 2;
	return true;
}


#ifdef __cplusplus
}
#endif

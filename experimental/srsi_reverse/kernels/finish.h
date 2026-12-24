/* finish.cu's C ABI: its sizes, which src/lib.rs mirrors. */
#pragma once

/* The fields of fb_srsi_finish's out, and of each row of its partials:
 * sum (2 y^2 - y y_x) / D, sum (2 y^2 + |y y_x|) / |D|, the live modes'
 * count, the smallest |D|, the largest |y / D| and the largest |D|. */
#define FB_SRSI_FINISH_FIELDS 6

/* The most blocks fb_srsi_finish launches, so its partials' rows. */
#define FB_SRSI_FINISH_BLOCKS 2048

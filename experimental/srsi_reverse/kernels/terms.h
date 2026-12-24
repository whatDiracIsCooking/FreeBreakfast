/* terms.cu's C ABI: its sizes, which src/lib.rs mirrors. */
#pragma once

/* The rows of fb_srsi_terms's dots, each a double a tuple: the ket's
 * sum g w, then each bra's sum g_I w, then each bra's sum y_I w; its
 * scratch is twice that, the absolute sums after the signed ones. */
#define FB_SRSI_TERMS_DOT_ROWS(nbra) (1 + 2 * (nbra))

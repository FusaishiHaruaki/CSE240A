//========================================================//
//  predictor.c                                           //
//  Source file for the Branch Predictor                  //
//                                                        //
//  Implements: Gshare, Tournament (Alpha 21264 style),   //
//              Custom = TAGE                             //
//========================================================//
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "predictor.h"

//
// TODO:Student Information
//
const char *studentName = "Shirley Bian, Michelle Huang";
const char *studentID   = "A17352505, A16800242";
const char *email       = "y1bian@ucsd.edu, leh003@ucsd.edu";

//------------------------------------//
//      Predictor Configuration       //
//------------------------------------//

// Handy Global for use in output routines
const char *bpName[4] = { "Static", "Gshare",
                          "Tournament", "Custom" };

int ghistoryBits; // Number of bits used for Global History
int lhistoryBits; // Number of bits used for Local History
int pcIndexBits;  // Number of bits used for PC index
int bpType;       // Branch Prediction Type
int verbose;

//------------------------------------//
//      Predictor Data Structures     //
//------------------------------------//

// 2-bit saturating counter states
#define SN 0
#define WN 1
#define WT 2
#define ST 3

static inline uint8_t ctr2_update(uint8_t c, uint8_t outcome) {
  if (outcome == TAKEN) return (c < ST) ? c + 1 : c;
  return (c > SN) ? c - 1 : c;
}

// ---------------- Gshare ----------------
static uint8_t  *gs_table;     // 2-bit counters
static uint32_t  gs_hist;      // global history register

// ---------------- Tournament ----------------
static uint8_t  *t_global;     // global predictor, indexed by ghistory
static uint8_t  *t_choice;     // choice predictor, indexed by ghistory
                               // (>=2 -> use global, <2 -> use local)
static uint32_t *t_lhist;      // local history table, indexed by PC
static uint8_t  *t_local;      // local predictor, indexed by local history
static uint32_t  t_ghist;
static uint8_t   t_gpred, t_lpred; // remembered from make_prediction

// ---------------- TAGE (custom) ----------------
// Budget estimate:
//   base   : 8192 x 2 = 16,384 bits
//   tagged : 5 x 512 x (3 + 10 + 2) = 38,400 bits
//   hist   : 64 bits
//   decay counter : 18 bits
//   total  : 54,866 bits (< 65,792 bits)
#define TAGE_NT        5
#define TAGE_BASE_BITS 13
#define TAGE_IDX_BITS  9
#define TAGE_TAG_BITS  10
#define TAGE_RESET_PERIOD (1u << 18)

typedef struct {
  uint8_t  ctr;  // 3-bit signed-ish counter (0..7), taken if >= 4
  uint8_t  u;    // 2-bit usefulness
  uint16_t tag;
} TageEntry;

static const int tage_len[TAGE_NT] = { 5, 10, 20, 40, 62 };

static uint8_t   *tage_base;
static TageEntry *tage_tab[TAGE_NT];
static uint64_t   tage_hist;
static uint32_t   tage_tick;

// State remembered between make_prediction and train_predictor
static int      tg_provider;     // -1 = base, else table index
static int      tg_alt;          // -1 = base, else table index
static uint8_t  tg_pred;         // final prediction
static uint8_t  tg_altpred;
static uint32_t tg_idx[TAGE_NT];
static uint16_t tg_tag[TAGE_NT];
static uint32_t tg_baseidx;

// XOR-fold the low 'len' bits of h down to 'bits' bits
static inline uint32_t fold(uint64_t h, int len, int bits) {
  uint64_t m = (len >= 64) ? ~0ULL : ((1ULL << len) - 1);
  h &= m;
  uint32_t r = 0;
  uint32_t mask = (1u << bits) - 1;
  while (len > 0) {
    r ^= (uint32_t)(h & mask);
    h >>= bits;
    len -= bits;
  }
  return r & mask;
}

static void tage_compute_indices(uint32_t pc) {
  uint32_t p = pc >> 2;
  tg_baseidx = p & ((1u << TAGE_BASE_BITS) - 1);
  for (int i = 0; i < TAGE_NT; i++) {
    uint32_t f_idx = fold(tage_hist, tage_len[i], TAGE_IDX_BITS);
    tg_idx[i] = (p ^ (p >> TAGE_IDX_BITS) ^ f_idx) & ((1u << TAGE_IDX_BITS) - 1);
    uint32_t f_t1 = fold(tage_hist, tage_len[i], TAGE_TAG_BITS);
    uint32_t f_t2 = fold(tage_hist, tage_len[i], TAGE_TAG_BITS - 1);
    tg_tag[i] = (p ^ f_t1 ^ (f_t2 << 1)) & ((1u << TAGE_TAG_BITS) - 1);
  }
}

//------------------------------------//
//        Predictor Functions         //
//------------------------------------//

// Initialize the predictor
//
void
init_predictor()
{
  switch (bpType) {
    case GSHARE: {
      size_t n = 1u << ghistoryBits;
      gs_table = malloc(n);
      memset(gs_table, WN, n);
      gs_hist = 0;
      break;
    }
    case TOURNAMENT: {
      size_t ng = 1u << ghistoryBits;
      size_t np = 1u << pcIndexBits;
      size_t nl = 1u << lhistoryBits;
      t_global = malloc(ng);
      t_choice = malloc(ng);
      t_lhist  = calloc(np, sizeof(uint32_t));
      t_local  = malloc(nl);
      memset(t_global, WN, ng);
      memset(t_choice, WT, ng);   // weakly prefer global
      memset(t_local,  WN, nl);
      t_ghist = 0;
      break;
    }
    case CUSTOM: {
      size_t nb = 1u << TAGE_BASE_BITS;
      tage_base = malloc(nb);
      memset(tage_base, WN, nb);
      for (int i = 0; i < TAGE_NT; i++) {
        size_t n = 1u << TAGE_IDX_BITS;
        tage_tab[i] = calloc(n, sizeof(TageEntry));
        for (size_t j = 0; j < n; j++) tage_tab[i][j].ctr = 3;
      }
      tage_hist = 0;
      tage_tick = 0;
      break;
    }
    default:
      break;
  }
}

// Make a prediction for conditional branch instruction at PC 'pc'
// Returning TAKEN indicates a prediction of taken; returning NOTTAKEN
// indicates a prediction of not taken
//
uint8_t
make_prediction(uint32_t pc)
{
  switch (bpType) {
    case STATIC:
      return TAKEN;

    case GSHARE: {
      uint32_t mask = (1u << ghistoryBits) - 1;
      uint32_t idx = (pc ^ gs_hist) & mask;
      return (gs_table[idx] >= WT) ? TAKEN : NOTTAKEN;
    }

    case TOURNAMENT: {
      uint32_t gmask = (1u << ghistoryBits) - 1;
      uint32_t pmask = (1u << pcIndexBits) - 1;
      uint32_t lmask = (1u << lhistoryBits) - 1;

      uint32_t gidx = t_ghist & gmask;
      uint32_t lh   = t_lhist[pc & pmask] & lmask;

      t_gpred = (t_global[gidx] >= WT) ? TAKEN : NOTTAKEN;
      t_lpred = (t_local[lh]    >= WT) ? TAKEN : NOTTAKEN;

      return (t_choice[gidx] >= WT) ? t_gpred : t_lpred;
    }

    case CUSTOM: {
      tage_compute_indices(pc);

      // Find provider (longest match) and alternate (next longest match)
      tg_provider = -1;
      tg_alt = -1;
      for (int i = TAGE_NT - 1; i >= 0; i--) {
        if (tage_tab[i][tg_idx[i]].tag == tg_tag[i]) {
          if (tg_provider < 0) tg_provider = i;
          else { tg_alt = i; break; }
        }
      }

      uint8_t base_pred = (tage_base[tg_baseidx] >= WT) ? TAKEN : NOTTAKEN;
      tg_altpred = (tg_alt >= 0)
          ? (tage_tab[tg_alt][tg_idx[tg_alt]].ctr >= 4 ? TAKEN : NOTTAKEN)
          : base_pred;

      if (tg_provider >= 0)
        tg_pred = (tage_tab[tg_provider][tg_idx[tg_provider]].ctr >= 4)
                  ? TAKEN : NOTTAKEN;
      else
        tg_pred = base_pred;
      return tg_pred;
    }

    default:
      break;
  }

  // If there is not a compatable bpType then return NOTTAKEN
  return NOTTAKEN;
}

// Train the predictor the last executed branch at PC 'pc' and with
// outcome 'outcome' (true indicates that the branch was taken, false
// indicates that the branch was not taken)
//
void
train_predictor(uint32_t pc, uint8_t outcome)
{
  switch (bpType) {
    case GSHARE: {
      uint32_t mask = (1u << ghistoryBits) - 1;
      uint32_t idx = (pc ^ gs_hist) & mask;
      gs_table[idx] = ctr2_update(gs_table[idx], outcome);
      gs_hist = ((gs_hist << 1) | (outcome & 1)) & mask;
      break;
    }

    case TOURNAMENT: {
      uint32_t gmask = (1u << ghistoryBits) - 1;
      uint32_t pmask = (1u << pcIndexBits) - 1;
      uint32_t lmask = (1u << lhistoryBits) - 1;

      uint32_t gidx = t_ghist & gmask;
      uint32_t pidx = pc & pmask;
      uint32_t lh   = t_lhist[pidx] & lmask;

      // Update choice only when the predictors disagree
      if (t_gpred != t_lpred) {
        // move toward the one that was correct
        t_choice[gidx] = ctr2_update(t_choice[gidx],
                                     (t_gpred == outcome) ? TAKEN : NOTTAKEN);
      }

      t_global[gidx] = ctr2_update(t_global[gidx], outcome);
      t_local[lh]    = ctr2_update(t_local[lh], outcome);

      t_lhist[pidx] = ((t_lhist[pidx] << 1) | (outcome & 1)) & lmask;
      t_ghist       = ((t_ghist << 1) | (outcome & 1)) & gmask;
      break;
    }

    case CUSTOM: {
      // Indices/tags from make_prediction are still valid (same branch)
      int p = tg_provider;

      // --- Update provider (or base) ---
      if (p >= 0) {
        TageEntry *e = &tage_tab[p][tg_idx[p]];
        if (outcome == TAKEN) { if (e->ctr < 7) e->ctr++; }
        else                  { if (e->ctr > 0) e->ctr--; }

        // Usefulness: provider differed from alternate
        if (tg_pred != tg_altpred) {
          if (tg_pred == outcome) { if (e->u < 3) e->u++; }
          else                    { if (e->u > 0) e->u--; }
        }
        // Also train the base when it is the alternate and provider is weak
        if (tg_alt < 0 && (e->ctr == 3 || e->ctr == 4))
          tage_base[tg_baseidx] = ctr2_update(tage_base[tg_baseidx], outcome);
      } else {
        tage_base[tg_baseidx] = ctr2_update(tage_base[tg_baseidx], outcome);
      }

      // --- Allocate on misprediction in a longer-history table ---
      if (tg_pred != outcome && p < TAGE_NT - 1) {
        int allocated = 0;
        for (int i = p + 1; i < TAGE_NT; i++) {
          TageEntry *e = &tage_tab[i][tg_idx[i]];
          if (e->u == 0) {
            e->tag = tg_tag[i];
            e->ctr = (outcome == TAKEN) ? 4 : 3; // weak
            e->u   = 0;
            allocated = 1;
            break;
          }
        }
        if (!allocated) {
          // No free slot: age usefulness so future allocations can succeed
          for (int i = p + 1; i < TAGE_NT; i++) {
            TageEntry *e = &tage_tab[i][tg_idx[i]];
            if (e->u > 0) e->u--;
          }
        }
      }

      // --- Periodic usefulness decay ---
      if (++tage_tick >= TAGE_RESET_PERIOD) {
        tage_tick = 0;
        for (int i = 0; i < TAGE_NT; i++)
          for (int j = 0; j < (1 << TAGE_IDX_BITS); j++)
            tage_tab[i][j].u >>= 1;
      }

      // --- Update global history ---
      tage_hist = (tage_hist << 1) | (outcome & 1);
      break;
    }

    default:
      break;
  }
}

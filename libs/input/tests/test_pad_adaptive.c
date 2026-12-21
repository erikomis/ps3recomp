/* cellPad's DualSense adaptive triggers: a DualSense gets a gun click on the
 * right trigger (pressed only past the break) and a light resistance on the
 * left; firing with the motors running makes the right trigger buzz, and it
 * clicks again afterwards; closing the controller frees both triggers. A
 * controller that refuses effects, and PS3_PAD_ADAPTIVE=0, keep free
 * triggers pressed past 3000 as before. The first effect report clears the
 * controller's power-save bits.
 *
 * The extras: the player lights follow the port, the light bar takes
 * PS3_PAD_LIGHT and is pulled towards red by the rumble (at most every
 * 40 ms), and gyro aim (PS3_PAD_GYRO) adds to the right stick only while the
 * input bound to L1 (aim) is held, following a rebind.
 *
 *   cc -std=gnu17 -I include -isystem /opt/homebrew/include \
 *      -isystem /opt/homebrew/include/SDL2 libs/input/tests/test_pad_adaptive.c \
 *      -o /tmp/test_pad_adaptive && /tmp/test_pad_adaptive
 *
 * Nothing links SDL: the test defines every SDL call the backend makes.
 */
#include "../cellPad.c"
#include <assert.h>
#include <sys/mman.h>
uint8_t* vm_base;
uint32_t ppu_vm_size;
int g_resv_store_active;
uint32_t g_ww_lo, g_ww_hi;
void ppu_resv_break_store(uint64_t ea) { (void)ea; }
void ps3_ww_report_inline(uint32_t a, uint64_t v, int w) { (void)a; (void)v; (void)w; }
int spu_coh_is_reserved(uint32_t a) { (void)a; return 0; }
void spu_coh_notify_write(uint32_t a) { (void)a; }
void spu_lockline_lock(void) {}
void spu_lockline_unlock(void) {}
/* the guest-memory writers' SPU coherence hooks (ppu_memory.h) */
uint64_t spu_lockline_mask_range(uint32_t ea, uint32_t len) { (void)ea; (void)len; return 0; }
void spu_lockline_lock_mask(uint64_t mask) { (void)mask; }
void spu_lockline_unlock_mask(uint64_t mask) { (void)mask; }
void spu_coh_notify_write_from_ppu(uint32_t addr) { (void)addr; }


/* ---- the fake SDL: one controller ------------------------------------------ */
static struct {
    int present, closed, ps5, refuse;
    Sint16 lt, rt;
    uint32_t buttons;            /* SDL_GameControllerButton bits */
    int effects;                 /* SendEffect calls */
    uint8_t last[47];            /* the last effect report */
} s_pad = { .present = 1, .ps5 = 1 };

int SDL_NumJoysticks(void) { return s_pad.present; }
SDL_bool SDL_IsGameController(int idx) { return idx == 0 && s_pad.present ? SDL_TRUE : SDL_FALSE; }
SDL_JoystickID SDL_JoystickGetDeviceInstanceID(int idx) { return idx == 0 ? 1 : -1; }
SDL_JoystickGUID SDL_JoystickGetDeviceGUID(int idx) { SDL_JoystickGUID g; memset(&g, 0, sizeof g); g.data[0] = (Uint8)idx; return g; }
const char* SDL_JoystickNameForIndex(int idx) { (void)idx; return "Fake DualSense"; }
SDL_GameController* SDL_GameControllerOpen(int idx) { (void)idx; s_pad.closed = 0; return (SDL_GameController*)&s_pad; }
void SDL_GameControllerClose(SDL_GameController* gc) { (void)gc; s_pad.closed = 1; }
SDL_bool SDL_GameControllerGetAttached(SDL_GameController* gc) { (void)gc; return s_pad.present ? SDL_TRUE : SDL_FALSE; }
const char* SDL_GameControllerName(SDL_GameController* gc) { (void)gc; return "Fake DualSense"; }
SDL_GameControllerType SDL_GameControllerGetType(SDL_GameController* gc)
{
    (void)gc; return s_pad.ps5 ? SDL_CONTROLLER_TYPE_PS5 : SDL_CONTROLLER_TYPE_XBOXONE;
}
SDL_bool SDL_GameControllerHasRumble(SDL_GameController* gc) { (void)gc; return SDL_TRUE; }
int SDL_GameControllerRumble(SDL_GameController* gc, Uint16 lo, Uint16 hi, Uint32 ms) { (void)gc; (void)lo; (void)hi; (void)ms; return 0; }
int SDL_GameControllerSendEffect(SDL_GameController* gc, const void* data, int size)
{
    (void)gc;
    assert(!s_pad.closed && size == 47);
    if (s_pad.refuse) return -1;
    memcpy(s_pad.last, data, 47);
    s_pad.effects++;
    return 0;
}
Uint8 SDL_GameControllerGetButton(SDL_GameController* gc, SDL_GameControllerButton b) { (void)gc; return (Uint8)(s_pad.buttons >> b & 1u); }
Sint16 SDL_GameControllerGetAxis(SDL_GameController* gc, SDL_GameControllerAxis a)
{
    (void)gc;
    return a == SDL_CONTROLLER_AXIS_TRIGGERLEFT ? s_pad.lt : a == SDL_CONTROLLER_AXIS_TRIGGERRIGHT ? s_pad.rt : 0;
}
void SDL_GameControllerUpdate(void) {}
int SDL_PeepEvents(SDL_Event* ev, int n, SDL_eventaction action, Uint32 lo, Uint32 hi) { (void)ev; (void)n; (void)action; (void)lo; (void)hi; return 0; }
Uint32 SDL_WasInit(Uint32 flags) { return flags; }
int SDL_InitSubSystem(Uint32 flags) { (void)flags; return 0; }
SDL_bool SDL_SetHint(const char* name, const char* value) { (void)name; (void)value; return SDL_TRUE; }
const char* SDL_GetError(void) { return "fake"; }
/* The extras: player lights, light bar and gyro, recorded (a DualSense has
 * a light bar and a gyro; the "Xbox" pad of the second half has neither). */
static struct { int player; int leds; Uint8 rgb[3]; int gyro_on; float gyro[3]; } s_x;
void SDL_GameControllerSetPlayerIndex(SDL_GameController* gc, int i) { (void)gc; s_x.player = i + 1; }
SDL_bool SDL_GameControllerHasLED(SDL_GameController* gc) { (void)gc; return s_pad.ps5 ? SDL_TRUE : SDL_FALSE; }
int SDL_GameControllerSetLED(SDL_GameController* gc, Uint8 r, Uint8 g, Uint8 b)
{
    (void)gc;
    assert(!s_pad.closed);
    s_x.rgb[0] = r; s_x.rgb[1] = g; s_x.rgb[2] = b; s_x.leds++;
    return 0;
}
SDL_bool SDL_GameControllerHasSensor(SDL_GameController* gc, SDL_SensorType t)
{
    (void)gc; return s_pad.ps5 && t == SDL_SENSOR_GYRO ? SDL_TRUE : SDL_FALSE;
}
int SDL_GameControllerSetSensorEnabled(SDL_GameController* gc, SDL_SensorType t, SDL_bool on)
{
    (void)gc; assert(t == SDL_SENSOR_GYRO); s_x.gyro_on = on; return 0;
}
int SDL_GameControllerGetSensorData(SDL_GameController* gc, SDL_SensorType t, float* d, int n)
{
    (void)gc; assert(t == SDL_SENSOR_GYRO && s_x.gyro_on);
    for (int i = 0; i < n && i < 3; i++) d[i] = s_x.gyro[i];
    return 0;
}

/* ---- helpers ---------------------------------------------------------------- */
static void poll_wait(int ms)
{
    usleep((unsigned)ms * 1000);
    cellPad_poll();
}
/* R2 as the title reads it: bit 0x02 of DIGITAL2. */
static int r2_down(void)
{
    const uint32_t ea = 0x2000;
    usleep((PAD_POLL_INTERVAL_MS + 2) * 1000);
    assert(cellPadGetData(0, (CellPadData*)(uintptr_t)ea) == CELL_OK);
    const uint8_t* b = vm_base + ea + 4 + CELL_PAD_BTN_OFFSET_DIGITAL2 * 2;
    return ((unsigned)b[0] << 8 | b[1]) & 0x02u ? 1 : 0;
}
/* The right stick as the title reads it (0-255, 127 = centre). */
static void right_stick(int* x, int* y)
{
    const uint32_t ea = 0x2000;
    usleep((PAD_POLL_INTERVAL_MS + 2) * 1000);
    assert(cellPadGetData(0, (CellPadData*)(uintptr_t)ea) == CELL_OK);
    const uint8_t* b = vm_base + ea + 4;
    *x = b[CELL_PAD_BTN_OFFSET_ANALOG_RIGHT_X * 2 + 1];
    *y = b[CELL_PAD_BTN_OFFSET_ANALOG_RIGHT_Y * 2 + 1];
}
static int light_is(unsigned rgb) { return s_x.rgb[0] == (rgb >> 16 & 0xFF) && s_x.rgb[1] == (rgb >> 8 & 0xFF) && s_x.rgb[2] == (rgb & 0xFF); }
static int right_mode(void) { return s_pad.last[10]; }
static int left_mode(void)  { return s_pad.last[21]; }
static void rumble(int large)
{
    CellPadActParam* act = (CellPadActParam*)(vm_base + 0x3000);
    act->motor[CELL_PAD_ACTUATOR_PARAM_SMALL] = 0;
    act->motor[CELL_PAD_ACTUATOR_PARAM_LARGE] = (u8)large;
    assert(cellPadSetActDirect(0, (CellPadActParam*)(uintptr_t)0x3000) == CELL_OK);
}

int main(void)
{
    unsetenv("PS3_PAD_SDL"); unsetenv("PS3_INPUT_MAP"); unsetenv("PS3_INPUT_MODE");
    unsetenv("PS3_RUMBLE"); unsetenv("PS3_RUMBLE_STRENGTH");
    unsetenv("PS3_PAD_ADAPTIVE"); unsetenv("PS3_PAD_FIRE_AT");
    unsetenv("PS3_PAD_LIGHT_HIT"); unsetenv("PS3_PAD_GYRO_MODE"); unsetenv("PS3_PAD_GYRO_INVERT_Y"); unsetenv("PS3_PAD_GYRO_DZ");
    setenv("PS3_PAD_LIGHT", "1e78ff", 1);    /* the port's electric blue */
    setenv("PS3_PAD_GYRO", "100", 1);
    vm_base = mmap(NULL, 0x10000, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(vm_base != MAP_FAILED);

    /* A DualSense: the gun click on the right, light resistance on the left. */
    assert(cellPadInit(4) == CELL_OK);
    assert(s_adapt[0].on && s_pad.effects == 1);
    assert(s_pad.last[0] == (0x04 | 0x08));
    assert(right_mode() == 0x25 && left_mode() == 0x21);
    assert(s_pad.last[11] == ((1 << 2) | (1 << 5)) && s_pad.last[12] == 0 && s_pad.last[13] == 5);
    assert(s_pad.last[1] == 0x02 && s_pad.last[9] == 0);    /* the first one clears the power-save bits */
    /* Player 1's lights, the light bar's colour, the gyro on. */
    assert(s_x.player == 1 && s_x.leds == 1 && light_is(0x1e78ff));
    assert(s_x.gyro_on);

    /* Pressed only past the break (half way), not at the first touch. */
    s_pad.rt = 6000;
    assert(!r2_down());
    s_pad.rt = 20000;
    assert(r2_down());

    /* Firing with the motors running: the right trigger buzzes ... */
    rumble(255);
    poll_wait(PAD_ADAPT_MIN_GAP_MS + 5);
    assert(right_mode() == 0x26 && left_mode() == 0x21);
    assert(s_pad.last[13] == 0xFF && s_pad.last[16] == 0x3F && s_pad.last[19] == 30);   /* amplitude 8 in all ten zones, 30 Hz */
    assert(s_pad.last[1] == 0);                               /* later reports leave the power bits */
    assert(light_is(0xff0000));                               /* full motors: the light bar is red */
    const int after_buzz = s_pad.effects;
    poll_wait(PAD_ADAPT_MIN_GAP_MS + 5);
    assert(s_pad.effects == after_buzz);                     /* unchanged: nothing re-sent */
    /* ... and clicks again when the shooting stops. */
    rumble(0);
    poll_wait(PAD_ADAPT_MIN_GAP_MS + 5);
    assert(right_mode() == 0x25);
    /* Motors running but the trigger let go (a hit, an explosion): a click. */
    rumble(255);
    s_pad.rt = 0;
    poll_wait(PAD_ADAPT_MIN_GAP_MS + 5);
    assert(right_mode() == 0x25);
    rumble(0);
    poll_wait(PAD_LIGHT_MIN_GAP_MS + 5);
    assert(light_is(0x1e78ff));                               /* the motors stop: blue again */

    /* Half the motors: half way to red. At most one light report per 40 ms. */
    rumble(128);
    poll_wait(PAD_LIGHT_MIN_GAP_MS + 5);
    assert(s_x.rgb[0] > 0x80 && s_x.rgb[0] < 0xA0 && s_x.rgb[1] > 0x30 && s_x.rgb[1] < 0x40 && s_x.rgb[2] > 0x70 && s_x.rgb[2] < 0x88);
    const int leds = s_x.leds;
    rumble(0);
    poll_wait(PAD_POLL_INTERVAL_MS + 2);                      /* a real poll, within the 40 ms */
    assert(s_x.leds == leds);                                 /* too soon: not re-sent */
    poll_wait(PAD_LIGHT_MIN_GAP_MS + 5);
    assert(s_x.leds == leds + 1 && light_is(0x1e78ff));
    poll_wait(PAD_LIGHT_MIN_GAP_MS + 5);
    assert(s_x.leds == leds + 1);                             /* unchanged: nothing re-sent */

    /* Gyro aim: only while aim (L1, the left shoulder) is held. */
    int x, y, cx, cy;
    right_stick(&cx, &cy);
    s_x.gyro[1] = 1.0f;                                       /* turning left at 1 rad/s */
    right_stick(&x, &y);
    assert(x == cx && y == cy);                               /* not aiming: nothing */
    s_pad.buttons = 1u << SDL_CONTROLLER_BUTTON_LEFTSHOULDER;
    right_stick(&x, &y);
    assert(x < cx - 60 && x > cx - 80 && y == cy);            /* half a full turn + the dead-zone lift: 0.55 left */
    s_x.gyro[1] = 0.0f; s_x.gyro[0] = 1.0f;                   /* tilting the top back */
    right_stick(&x, &y);
    assert(x == cx && y < cy - 60 && y > cy - 80);            /* looks up */
    s_x.gyro[0] = 0.01f;                                      /* the resting gyro's jitter: nothing */
    right_stick(&x, &y);
    assert(x == cx && y == cy);
    s_x.gyro[0] = 50.0f;                                      /* a flick: the stick's end, no wrap */
    right_stick(&x, &y);
    assert(y == 0);
    /* Aim rebound to the left trigger: the shoulder no longer turns it on. */
    s_x.gyro[0] = 0.0f; s_x.gyro[1] = -1.0f;
    PadInputMap m;
    cellPad_host_input_map(&m);
    pim_rebind(&m, PIM_SEC_CONTROLLER, PIM_L1, PIM_PAD_TRIGGER_LEFT);
    cellPad_host_set_input_map(&m);
    right_stick(&x, &y);
    assert(x == cx);
    s_pad.buttons = 0; s_pad.lt = 20000;
    right_stick(&x, &y);
    assert(x > cx + 60 && x < cx + 80);                       /* turning right */
    s_pad.lt = 0; s_x.gyro[1] = 0.0f;
    pim_defaults(&m);
    cellPad_host_set_input_map(&m);

    /* Closing frees both triggers. */
    const int before_end = s_pad.effects;
    assert(cellPadEnd() == CELL_OK);
    assert(s_pad.closed && s_pad.effects == before_end + 1);
    assert(right_mode() == 0x05 && left_mode() == 0x05);

    /* Not a DualSense: no effects, the usual press point. */
    s_pad.ps5 = 0;
    const int before_xbox = s_pad.effects;
    assert(cellPadInit(4) == CELL_OK);
    assert(!s_adapt[0].on && s_pad.effects == before_xbox);
    assert(!s_extra[0].led && !s_extra[0].gyro);              /* no light bar, no gyro */
    s_pad.rt = 6000;
    assert(r2_down());
    assert(cellPadEnd() == CELL_OK && s_pad.effects == before_xbox);

    /* A DualSense that refuses the effect: the same. */
    s_pad.ps5 = 1; s_pad.refuse = 1;
    assert(cellPadInit(4) == CELL_OK);
    assert(!s_adapt[0].on);
    assert(r2_down());
    assert(cellPadEnd() == CELL_OK);

    printf("test_pad_adaptive: all passed\n");
    return 0;
}

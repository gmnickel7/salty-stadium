/* Minimal mupen64plus input plugin: pads 1-2 present, buttons set by the host
   process through si_set_buttons(). Load this .so into the host with RTLD_GLOBAL
   before attaching it to the core so both share one copy of the state. */
#define M64P_PLUGIN_PROTOTYPES 1
#include <string.h>
#include <mupen64plus/m64p_types.h>
#include <mupen64plus/m64p_plugin.h>

static volatile unsigned int g_buttons[4];
static int g_present[4] = {1, 1, 0, 0};
static CONTROL *g_controls;

EXPORT void CALL si_set_buttons(int port, unsigned int value) { if (port >= 0 && port < 4) g_buttons[port] = value; }
EXPORT unsigned int CALL si_get_buttons(int port) { return (port >= 0 && port < 4) ? g_buttons[port] : 0; }
EXPORT void CALL si_set_present(int port, int present) { if (port >= 0 && port < 4) g_present[port] = present; }

EXPORT m64p_error CALL PluginStartup(m64p_dynlib_handle h, void *ctx, void (*dbg)(void *, int, const char *)) { return M64ERR_SUCCESS; }
EXPORT m64p_error CALL PluginShutdown(void) { return M64ERR_SUCCESS; }
EXPORT m64p_error CALL PluginGetVersion(m64p_plugin_type *t, int *v, int *api, const char **name, int *caps) {
    if (t) *t = M64PLUGIN_INPUT;
    if (v) *v = 0x010000;
    if (api) *api = 0x020100;
    if (name) *name = "Salty Stadium scripted input";
    if (caps) *caps = 0;
    return M64ERR_SUCCESS;
}
EXPORT void CALL InitiateControllers(CONTROL_INFO info) {
    g_controls = info.Controls;
    for (int i = 0; i < 4; i++) {
        info.Controls[i].Present = g_present[i];
        info.Controls[i].RawData = 0;
        info.Controls[i].Plugin = PLUGIN_NONE;
    }
}
EXPORT void CALL GetKeys(int port, BUTTONS *keys) { keys->Value = g_buttons[port & 3]; }
EXPORT void CALL ControllerCommand(int c, unsigned char *cmd) {}
EXPORT void CALL ReadController(int c, unsigned char *cmd) {}
EXPORT int CALL RomOpen(void) { return 1; }
EXPORT void CALL RomClosed(void) {}
EXPORT void CALL SDL_KeyDown(int m, int k) {}
EXPORT void CALL SDL_KeyUp(int m, int k) {}

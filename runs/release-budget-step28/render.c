/* Optional display preview for the plotting script's SVG. */
#include <stdio.h>
extern int FcConfigAppFontAddFile(void *, const char *);
extern void *rsvg_handle_new_from_file(const char *, void *);
extern int rsvg_handle_render_cairo(void *, void *);
extern void *cairo_image_surface_create(int, int, int);
extern void *cairo_create(void *);
extern void cairo_scale(void *, double, double);
extern int cairo_surface_write_to_png(void *, const char *);
int main(int argc, char **argv){
    if (argc != 3 || !FcConfigAppFontAddFile(NULL, "/mnt/c/Windows/Fonts/msyh.ttc")) return 1;
    void *svg = rsvg_handle_new_from_file(argv[1],NULL);
    void *surface = cairo_image_surface_create(0, 1800, 1065);
    void *ctx = cairo_create(surface);
    cairo_scale(ctx,1.5,1.5);
    if(!svg || !rsvg_handle_render_cairo(svg,ctx)) return 2;
    return cairo_surface_write_to_png(surface,argv[2]);
}

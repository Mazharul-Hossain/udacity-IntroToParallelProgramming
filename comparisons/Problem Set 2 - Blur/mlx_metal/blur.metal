uint pixel = thread_position_in_grid.x;
int w = info[0], h = info[1], batch = info[2], k = info[3];
if (pixel >= uint(w*h*batch)) return;
int frame = int(pixel)/(w*h), local = int(pixel)%(w*h);
int row = local/w, col = local%w;
for (int channel=0; channel<3; ++channel) {
    volatile float accum = 0.0f;
    for (int y=0; y<k; ++y) {
        int r = clamp(row+y-k/2, 0, h-1);
        for (int x=0; x<k; ++x) {
            int c = clamp(col+x-k/2, 0, w-1);
            volatile float product = weights[y*k+x]*float(rgba[4*(frame*w*h+r*w+c)+channel]);
            accum = accum+product;
        }
    }
    blurred[4*pixel+channel] = uchar(accum);
}
blurred[4*pixel+3] = 255;

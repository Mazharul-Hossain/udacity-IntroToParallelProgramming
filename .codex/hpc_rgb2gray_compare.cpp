#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const cv::Mat cpu = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
    const cv::Mat gpu = cv::imread(argv[2], cv::IMREAD_GRAYSCALE);
    if (cpu.empty() || gpu.empty() || cpu.size() != gpu.size()) {
        std::cerr << "Missing output image or incompatible dimensions\n";
        return 2;
    }
    cv::Mat difference;
    cv::absdiff(cpu, gpu, difference);
    double maximum;
    cv::minMaxLoc(difference, nullptr, &maximum);
    const int mismatches = cv::countNonZero(difference);
    std::cout << "width=" << cpu.cols << "\nheight=" << cpu.rows
              << "\nmismatched_pixels=" << mismatches
              << "\nmax_byte_difference=" << maximum << '\n';
    return mismatches == 0 ? 0 : 1;
}

#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <vector>

// ConvBlock: A convolutional block with optional batch normalization
struct ConvBlockImpl : torch::nn::Module
{
    torch::nn::Sequential block;

    ConvBlockImpl(int64_t in_channels, int64_t out_channels, int64_t kernel_size, int64_t pad, bool bias = true, bool bn = true)
    {
        if (bn)
        {
            block = torch::nn::Sequential(
                torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, out_channels, kernel_size).padding(pad).bias(bias)),
                torch::nn::ReLU(),
                torch::nn::BatchNorm2d(out_channels));
        }
        else
        {
            block = torch::nn::Sequential(
                torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, out_channels, kernel_size).padding(pad).bias(bias)),
                torch::nn::ReLU());
        }
        register_module("block", block);
    }

    torch::Tensor forward(torch::Tensor x)
    {
        return block->forward(x);
    }
};
TORCH_MODULE(ConvBlock);

// BallTrackerNet: Deep network for ball detection
struct BallTrackerNetImpl : torch::nn::Module
{
    int64_t out_channels;
    torch::nn::Sequential encoder, decoder;
    torch::nn::Softmax softmax;

    BallTrackerNetImpl(int64_t out_channels_ = 256, bool bn = true)
        : out_channels(out_channels_), softmax(torch::nn::Softmax(1))
    {

        // Encoder
        encoder = torch::nn::Sequential(
            ConvBlock(9, 64, 3, 1, true, bn),
            ConvBlock(64, 64, 3, 1, true, bn),
            torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2)),
            ConvBlock(64, 128, 3, 1, true, bn),
            ConvBlock(128, 128, 3, 1, true, bn),
            torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2)),
            ConvBlock(128, 256, 3, 1, true, bn),
            ConvBlock(256, 256, 3, 1, true, bn),
            ConvBlock(256, 256, 3, 1, true, bn),
            torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2)),
            ConvBlock(256, 512, 3, 1, true, bn),
            ConvBlock(512, 512, 3, 1, true, bn),
            ConvBlock(512, 512, 3, 1, true, bn));
        register_module("encoder", encoder);

        // Decoder
        decoder = torch::nn::Sequential(
            torch::nn::Upsample(torch::nn::UpsampleOptions().scale_factor(std::vector<double>{2, 2}).mode(torch::kNearest)),
            ConvBlock(512, 256, 3, 1, true, bn),
            ConvBlock(256, 256, 3, 1, true, bn),
            ConvBlock(256, 256, 3, 1, true, bn),
            torch::nn::Upsample(torch::nn::UpsampleOptions().scale_factor(std::vector<double>{2, 2}).mode(torch::kNearest)),
            ConvBlock(256, 128, 3, 1, true, bn),
            ConvBlock(128, 128, 3, 1, true, bn),
            torch::nn::Upsample(torch::nn::UpsampleOptions().scale_factor(std::vector<double>{2, 2}).mode(torch::kNearest)),
            ConvBlock(128, 64, 3, 1, true, bn),
            ConvBlock(64, 64, 3, 1, true, bn),
            ConvBlock(64, out_channels, 3, 1, true, bn));
        register_module("decoder", decoder);

        register_module("softmax", softmax);

        _init_weights();
    }

    torch::Tensor forward(torch::Tensor x, bool testing = false)
    {
        int64_t batch_size = x.size(0);
        auto features = encoder->forward(x);
        auto scores_map = decoder->forward(features);
        auto output = scores_map.reshape({batch_size, out_channels, -1});
        if (testing)
        {
            output = softmax->forward(output);
        }
        return output;
    }

    void _init_weights()
    {
        for (auto &module : modules(/*include_self=*/false))
        {
            if (auto *conv = dynamic_cast<torch::nn::Conv2dImpl *>(module.get()))
            {
                torch::nn::init::uniform_(conv->weight, -0.05, 0.05);
                if (conv->options.bias())
                {
                    torch::nn::init::constant_(conv->bias, 0);
                }
            }
            else if (auto *bn = dynamic_cast<torch::nn::BatchNorm2dImpl *>(module.get()))
            {
                torch::nn::init::constant_(bn->weight, 1);
                torch::nn::init::constant_(bn->bias, 0);
            }
        }
    }

    // Inference: expects input tensor of shape (1, 9, 360, 640) or (9, 360, 640)
    std::pair<int, int> inference(torch::Tensor frames)
    {
        this->eval();
        torch::NoGradGuard no_grad;
        if (frames.dim() == 3)
        {
            frames = frames.unsqueeze(0);
        }
        if (frames.device() != torch::kCPU && !torch::cuda::is_available())
        {
            frames = frames.to(torch::kCPU);
        }
        auto output = this->forward(frames, true);
        output = output.argmax(1).cpu();
        if (out_channels == 2)
        {
            output = output * 255;
        }
        // Convert to uint8 before passing to OpenCV
        output = output.to(torch::kUInt8);
        auto result = get_center_ball(output);
        return result;
    }

    // Get center of ball using HoughCircles
    std::pair<int, int> get_center_ball(torch::Tensor output)
    {
        // output: (batch, H, W) or (H, W)
        cv::Mat out_img;
        if (output.dim() == 3)
        {
            // (batch, H, W)
            out_img = cv::Mat(360, 640, CV_8U, output[0].contiguous().data_ptr<uint8_t>());
        }
        else
        {
            out_img = cv::Mat(360, 640, CV_8U, output.contiguous().data_ptr<uint8_t>());
        }

        // Resize to (640, 360) if needed
        cv::Mat heatmap;
        cv::resize(out_img, heatmap, cv::Size(640, 360), 0, 0, cv::INTER_NEAREST);

        // Threshold
        cv::threshold(heatmap, heatmap, 127, 255, cv::THRESH_BINARY);

        // HoughCircles
        std::vector<cv::Vec3f> circles;
        cv::HoughCircles(heatmap, circles, cv::HOUGH_GRADIENT, 1, 1, 50, 8, 2, 7);

        if (!circles.empty())
        {
            // Only one tennis ball detected
            if (circles.size() == 1)
            {
                int x = static_cast<int>(circles[0][0]);
                int y = static_cast<int>(circles[0][1]);
                return {x, y};
            }
        }
        return {-1, -1};
    }
};
TORCH_MODULE(BallTrackerNet);

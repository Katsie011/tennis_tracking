// module;

// export BallDetection;

#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <stdio.h>
#include <iostream>
#include <vector>

#include "BallTrackNet.cpp"


/**
 * What do we use to replace:
 *  numpy
 *  PIL - for Image and ImageDraw
 *  torch
 *  cv2
 */

struct position
{
    int x;
    int y;
};

struct three_pos
{
    position first;
    position second;
    position third;
};

class BallDetector
{
private:
    /* data */

    // video output
    int video_width = 0;
    int video_height = 0;

    // model information
    int model_input_width = 640;
    int model_input_height = 360;
    int threshold_dist = 100;

    // tracking coords
    std::vector<position> xy_coordinates;
    std::vector<position> bounces;

    cv::Mat current_frame;     // TODO these probably need to be cv2 images
    cv::Mat last_frame;        // TODO these probably need to be cv2 images
    cv::Mat before_last_frame; // TODO these probably need to be cv2 images

    cv::Mat resize_and_scale(cv::Mat input);

public:
    /// @brief Loads in the model weights
    ///        Initialises the
    BallDetector(int out_channels = 2)
    {
        this->current_frame = -1;
    }

    ~BallDetector()
    {
    }

    std::vector<position> get_coordinates()
    {
        return this->xy_coordinates;
    }

    std::vector<position> detectBall(cv::Mat frame);
    cv::Mat combine_three_frames(cv::Mat frame1, cv::Mat frame2, cv::Mat frame3, int width, int height);
};

cv::Mat BallDetector::resize_and_scale(cv::Mat input_frame)
{
    cv::Mat img_resized;
    cv::resize(input_frame, img_resized, cv::Size(this->model_input_width, this->model_input_height)) ;

    cv::Mat img_float;
    img_resized.convertTo(img_float, CV_32F, 1.0 / 255.0);

    return img_float;
}

cv::Mat BallDetector::combine_three_frames(cv::Mat frame1, cv::Mat frame2, cv::Mat frame3, int width, int height)
{

    // Resize and type converting for each frame
    cv::Mat img1 = resize_and_scale(frame1);
    cv::Mat img2 = resize_and_scale(frame2);
    cv::Mat img3 = resize_and_scale(frame3);

    // combine three imgs to  (width , height, rgb*3)
    std::vector<cv::Mat> frame_vec = {img1, img2, img3};
    cv::Mat merged_frames;
    cv::merge(frame_vec, merged_frames);

    // TrackNet  is 'channels_first', so we need to change the axis
    // from (height, width, channels) to (channels, height, width)

    std::vector<cv::Mat> frame_channels;
    cv::split(merged_frames, frame_channels);

    int sizes[] = {9, this->model_input_height, this->model_input_width};
    cv::Mat channels_first_img = cv::Mat(3, sizes, CV_32F);

    float *destination_ptr = (float *)channels_first_img.data;
    for (cv::Mat channel : frame_channels)
    {
        int num_elem = channel.elemSize() * channel.total();
        memcpy(destination_ptr, channel.data, num_elem);

        // not num_elem because we're increasing a float pointer and not a char pointer
        destination_ptr += channel.total();
    }
    return channels_first_img;
}

std::vector<position> BallDetector::detectBall(cv::Mat frame)
{
    if (this->video_height == 0)
    {
        this->video_height = frame.rows;
        this->video_width = frame.cols;
    }

    // detect only if 3 frames have already been
    if (!last_frame.empty())
    {
        // We have filled all our frames and can now detect
        cv::Mat frames = combine_three_frames(current_frame, before_last_frame, last_frame, video_width, video_height);



        frames = (torch.from_numpy(frames) / 255).to(self.device)
        # Inference (forward pass)
        x, y = self.detector.inference(frames)
        if x is not None:
            # Rescale the indices to fit frame dimensions
            x = int(x * (self.video_width / self.model_input_width))
            y = int(y * (self.video_height / self.model_input_height))

            # Check distance from previous location and remove outliers
            if self.xy_coordinates[-1][0] is not None:
                if np.linalg.norm(np.array([x,y]) - self.xy_coordinates[-1]) > self.threshold_dist:
                    x, y = None, None
        self.xy_coordinates = np.append(self.xy_coordinates, np.array([[x, y]]), axis=0)






    }

    // Now, shift the frames for the next iteration
    last_frame = before_last_frame;
    before_last_frame = current_frame;
    frame.copyTo(current_frame);

    return this->xy_coordinates;
}

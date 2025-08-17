#include "Visualization.h"
#include <iostream>
#include <sstream>

Visualization::Visualization(int display_width, int display_height)
    : display_width(display_width), display_height(display_height),
      show_trail(true), show_model_input(true), trail_length(20)
{
}

void Visualization::visualizeFrame(const cv::Mat &current_frame,
                                   const cv::Mat &last_frame,
                                   const cv::Mat &before_last_frame,
                                   const Position &ball_position,
                                   const std::vector<Position> &ball_trail,
                                   int frame_number)
{

    // Create the main display
    cv::Mat display = current_frame.clone();

    // Draw ball trail if enabled
    if (show_trail && !ball_trail.empty())
    {
        display = drawBallTrail(display, ball_trail);
    }

    // Draw current ball position
    if (ball_position.isValid())
    {
        cv::circle(display, cv::Point(ball_position.x, ball_position.y), 25, cv::Scalar(0, 255, 0), 3);
        cv::putText(display, "BALL", cv::Point(ball_position.x + 30, ball_position.y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
    }

    // Add text overlay
    display = addTextOverlay(display, ball_position, frame_number);

    // Show model input if enabled
    if (show_model_input && !last_frame.empty() && !before_last_frame.empty())
    {
        cv::Mat model_display = createModelInputDisplay(current_frame, last_frame, before_last_frame);

        // Create side-by-side display
        cv::Mat combined = createSideBySideDisplay(display, model_display);

        // Show the combined display
        cv::imshow("Ball Detection - Frame " + std::to_string(frame_number), combined);
    }
    else
    {
        // Show just the main frame
        cv::imshow("Ball Detection - Frame " + std::to_string(frame_number), display);
    }

    // Wait for key press (adjust delay as needed)
    int key = cv::waitKey(100); // 100ms delay

    // Handle key presses
    if (key == 'q' || key == 27)
    { // 'q' or ESC to quit
        cv::destroyAllWindows();
    }
    else if (key == 's')
    { // 's' to save
        saveVisualization("frame_" + std::to_string(frame_number) + "_visualization.jpg");
    }
    else if (key == 't')
    { // 't' to toggle trail
        show_trail = !show_trail;
    }
    else if (key == 'm')
    { // 'm' to toggle model input
        show_model_input = !show_model_input;
    }
}

cv::Mat Visualization::createModelInputDisplay(const cv::Mat &frame1, const cv::Mat &frame2, const cv::Mat &frame3)
{
    // Resize frames to consistent size for display
    cv::Mat resized1, resized2, resized3;
    cv::resize(frame1, resized1, cv::Size(200, 150));
    cv::resize(frame2, resized2, cv::Size(200, 150));
    cv::resize(frame3, resized3, cv::Size(200, 150));

    // Create a combined display
    cv::Mat combined(150, 600, CV_8UC3, cv::Scalar(0, 0, 0));

    // Place frames side by side
    resized1.copyTo(combined(cv::Rect(0, 0, 200, 150)));
    resized2.copyTo(combined(cv::Rect(200, 0, 200, 150)));
    resized3.copyTo(combined(cv::Rect(400, 0, 200, 150)));

    // Add labels
    cv::putText(combined, "Current", cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
    cv::putText(combined, "Previous", cv::Point(210, 20), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
    cv::putText(combined, "2 Frames Ago", cv::Point(410, 20), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);

    return combined;
}

cv::Mat Visualization::drawBallTrail(const cv::Mat &frame, const std::vector<Position> &trail)
{
    cv::Mat result = frame.clone();

    if (trail.size() < 2)
        return result;

    // Draw trail with fading colors
    int start_idx = std::max(0, static_cast<int>(trail.size()) - trail_length);

    for (int i = start_idx; i < trail.size() - 1; i++)
    {
        if (trail[i].isValid() && trail[i + 1].isValid())
        {
            // Calculate color intensity based on recency
            double alpha = static_cast<double>(i - start_idx) / trail_length;
            int blue = static_cast<int>(255 * alpha);
            int green = static_cast<int>(255 * (1 - alpha));

            cv::line(result, cv::Point(trail[i].x, trail[i].y),
                     cv::Point(trail[i + 1].x, trail[i + 1].y),
                     cv::Scalar(blue, green, 0), 2);

            // Draw small circles at trail points
            cv::circle(result, cv::Point(trail[i].x, trail[i].y), 3, cv::Scalar(blue, green, 0), -1);
        }
    }

    return result;
}

cv::Mat Visualization::addTextOverlay(const cv::Mat &frame, const Position &ball_pos, int frame_number)
{
    cv::Mat result = frame.clone();

    // Add frame number
    cv::putText(result, "Frame: " + std::to_string(frame_number),
                cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(255, 255, 255), 2);

    // Add ball position info
    if (ball_pos.isValid())
    {
        std::string pos_text = "Ball: (" + std::to_string(ball_pos.x) + ", " + std::to_string(ball_pos.y) + ")";
        cv::putText(result, pos_text, cv::Point(10, 70),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
    }
    else
    {
        cv::putText(result, "Ball: Not detected", cv::Point(10, 70),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);
    }

    // Add controls info
    cv::putText(result, "Controls: q=quit, s=save, t=toggle trail, m=toggle model input",
                cv::Point(10, result.rows - 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);

    return result;
}

cv::Mat Visualization::createSideBySideDisplay(const cv::Mat &original, const cv::Mat &processed)
{
    // Resize both to same height
    cv::Mat resized_original, resized_processed;
    cv::resize(original, resized_original, cv::Size(display_width, display_height));
    cv::resize(processed, resized_processed, cv::Size(600, display_height));

    // Create combined display
    cv::Mat combined(display_height, display_width + 600, CV_8UC3);

    // Copy images side by side
    resized_original.copyTo(combined(cv::Rect(0, 0, display_width, display_height)));
    resized_processed.copyTo(combined(cv::Rect(display_width, 0, 600, display_height)));

    // Add separator line
    cv::line(combined, cv::Point(display_width, 0), cv::Point(display_width, display_height),
             cv::Scalar(255, 255, 255), 2);

    return combined;
}

void Visualization::saveVisualization(const std::string &filename)
{
    // This would save the current display
    // Implementation depends on what you want to save
    std::cout << "Saving visualization to: " << filename << std::endl;
}
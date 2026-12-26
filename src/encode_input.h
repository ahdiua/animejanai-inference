/* The encoder and the offline task wizard must agree on the video stream,
 * padded input dimensions and frame rate passed to aji_select_chain. */
#pragma once

#include <libavformat/avformat.h>

static inline int encode_video_stream(AVFormatContext *fmt, const AVCodec **codec)
{
    return av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, codec, 0);
}

static inline AVRational encode_frame_rate(AVFormatContext *fmt, AVStream *stream)
{
    AVRational fps = av_guess_frame_rate(fmt, stream, NULL);
    const AVRational fallback = {24000, 1001};
    return fps.num == 0 ? fallback : fps;
}

static inline int encode_even_size(int size)
{
    return size + (size & 1);
}

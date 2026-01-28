FFmpeg Command Logs
This document contains a list of FFmpeg commands that were tested and executed for the AI Video Editor project. Each command has been run against project assets to verify its behavior.
Table of Contents
**Video Manipulation
Audio Manipulation & Integration
Cinematic Effects & Color Grading
Diagnostic and Corrective Commands**
1. Video Manipulation
A series of commands for structural and transformative video edits.
code
Bash
# Merge multiple videos listed in `join.txt` into one. (SUCCESS)
# Note: join.txt must contain one `file 'filename.mp4'` per line.
ffmpeg -f concat -safe 0 -i join.txt -c copy joined.mp4

# Crop a video to 640x360, starting from the top-left corner (0,0). (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -vf "crop=640:360:0:0" crop.mp4

# Crop a video to 960x720. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -vf "crop=960:720:0" crop2.mp4

# Horizontally flip (mirror) a video. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -vf "hflip" flip.mp4

# Change video speed. (FAILED)
# Reason: The expression 'PTS' is case-sensitive and must be uppercase.
ffmpeg -i test_lakshmi_00038.mp4 -vf "setpts=0.5pts" slow.mp4
# CORRECTED VERSION (not in log but for reference):
# `ffmpeg -i test_lakshmi_00038.mp4 -vf "setpts=2.0*PTS" -af "atempo=0.5" slow_video.mp4`
# Note: setpts=2.0 slows video to half speed. atempo=0.5 slows audio to half speed.

# Add an image as a cover/thumbnail to a video file. (SUCCESS)
# This command adds the image as a separate stream, viewable as a thumbnail.
ffmpeg -i test_lakshmi_00038.mp4 -i coverimg.jpg -c copy -map 0 -map 1 cover.mp4

# Add letterbox (black bars) for a cinematic aspect ratio. (SUCCESS)
# This scales the 1024x720 video to a 2.35:1 aspect ratio.
ffmpeg -i test_lakshmi_00038.mp4 -vf "scale=1024:435,pad=1024:720:(ow-iw)/2:(oh-ih)/2" -pix_fmt yuv420p output_letterbox.mp4

# Apply fade-in and fade-out effects. (SUCCESS)
# Fades in over the first 30 frames and fades out starting at frame 330 for 30 frames.
ffmpeg -i test_lakshmi_00038.mp4 -vf "fade=in:0:30,fade=out:330:30" fade.mp4
2. Audio Manipulation & Integration
Commands for modifying audio files and adding them to videos.
code
Bash
# Slow down an audio file to 50% speed, preserving pitch. (SUCCESS)
ffmpeg -i sweeping.mp3 -filter:a "atempo=0.5" sweeping_half_speed.mp3

# Slow down an audio file to 60% speed. (SUCCESS)
ffmpeg -i sweeping.mp3 -filter:a "atempo=0.6" sweeping_60%_speed.mp3

# Attempt to slow down audio to 25% speed in one step. (FAILED)
# Reason: The `atempo` filter's range is [0.5, 100.0]. The value 0.25 is out of range.
ffmpeg -i sweeping.mp3 -filter:a "atempo=0.25" sweeping_quarter_speed.mp3

# Correctly slow down audio to 25% speed by chaining two 50% speed filters. (SUCCESS)
ffmpeg -i sweeping.mp3 -filter:a "atempo=0.5,atempo=0.5" sweeping_quarter_speed.mp3

# Add an audio track to a video. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -i sweeping.mp3 -c:v copy -c:a aac -map 0:v:0 -map 1:a:0 with_audio.mp4

# Add an audio track that loops to fill the video duration. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -stream_loop -1 -i sweeping_60%_speed.mp3 -c:v copy -c:a aac -map 0:v:0 -map 1:a:0 -shortest with_looped_audio.mp4

# Add an audio track with a 1-second delay at the start. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -i sweeping.mp3 -filter_complex "[1:a]adelay=1000|1000[a]" -map 0:v:0 -map "[a]" -c:v copy -shortest with_delayed_audio.mp4

# Combine two audio clips sequentially, then add them to the video with a 1-second delay. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -i sweeping_60%_speed.mp3 -i sweeping_half_speed.mp3 \
-filter_complex "[1:a][2:a]concat=n=2:v=0:a=1[a_concatenated];[a_concatenated]adelay=1000|1000[a_out]" \
-map 0:v:0 -map "[a_out]" -c:v copy -c:a aac -shortest with_sequential_audio.mp4
3. Cinematic Effects & Color Grading
Commands focused on changing the visual style of the video.
code
Bash
# Convert a video to Black & White. (SUCCESS)
# The initial attempt failed due to the '&' character in the filename. Quoting fixes it.
ffmpeg -i test_lakshmi_00038.mp4 -vf "colorchannelmixer=.3:.4:.3:0:.3:.4:.3:0:.3:.4:.3" "B&W.mp4"

# Apply a "Teal and Orange" color grade effect. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -vf "curves=r='0/0.1 0.5/0.3 1/0.9':g='0/0 0.5/0.45 1/1':b='0/0.2 0.5/0.6 1/1'" -pix_fmt yuv420p output_teal_orange.mp4

# Add a vignette (darkened corners) effect. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -vf "vignette=angle=PI/4" -pix_fmt yuv420p output_vignette.mp4

# Add film grain effect. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -vf "noise=alls=10:allf=t+u" -pix_fmt yuv420p output_grain.mp4

# Apply a full cinematic recipe: Teal/Orange, vignette, and film grain. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -vf "curves=r='0/0.05 0.5/0.4 1/0.95':b='0/0.1 0.5/0.55 1/1', vignette=angle=PI/5, noise=alls=7:allf=t+u" -pix_fmt yuv420p output_cinematic.mp4

# Adjust color balance: Increase red saturation. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -vf colorbalance=rs=0.9 -pix_fmt yuv420p colorbalance_420.mp4

# Adjust color balance: Increase blue saturation. (SUCCESS)
ffmpeg -i test_lakshmi_00038.mp4 -vf colorbalance=bs=0.9 -pix_fmt yuv420p colorbalance2.mp4
4. Diagnostic and Corrective Commands
Commands used to diagnose and fix issues, particularly with audio clarity.
code
Bash
# Initial attempt to improve audio clarity. Resulted in louder, not clearer sound.
ffmpeg -i with_sequential_audio.mp4 -c:v copy -af "highpass=f=100, equalizer=f=5000:width_type=q:width=2:gain=5, loudnorm" with_sequential_audio_clear.mp4

# Diagnostic Test 1: Boost upper-mid frequencies (3000 Hz) for clarity.
ffmpeg -i with_sequential_audio.mp4 -t 4 -c:v copy -af "highpass=f=100, equalizer=f=3000:width_type=q:width=2:gain=8, loudnorm" test_clarity_3000Hz.mp4

# Diagnostic Test 2: Boost high frequencies (7000 Hz) for crispness.
ffmpeg -i with_sequential_audio.mp4 -t 4 -c:v copy -af "highpass=f=100, equalizer=f=7000:width_type=q:width=2:gain=8, loudnorm" test_clarity_7000Hz.mp4

# Diagnostic Test 3: Boost very-high frequencies (10000 Hz) for air/sparkle.
ffmpeg -i with_sequential_audio.mp4 -t 4 -c:v copy -af "highpass=f=100, equalizer=f=10000:width_type=q:width=2:gain=8, loudnorm" test_clarity_10000Hz.mp4
# ai-video-editor
# ai-video-editor

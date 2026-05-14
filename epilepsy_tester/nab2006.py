import cv2
import numpy as np
import os
import json
from pathlib import Path
from iris_pse_detection.configuration import Configuration, TransitionTrackerParams
from iris_pse_detection.flash_detection import FlashDetection
from iris_pse_detection.frame_data import FrameData
from iris_pse_detection.result import AnalysisResult, Result, TotalFlashIncidents, FlashResult
from iris_pse_detection.video_analyser import VideoAnalyser, VideoInfo
from iris_pse_detection.pattern_detection import PatternDetection

class NAB2006TransitionTracker:
    def __init__(self, fps):
        self.fps = fps
        self.lum_transitions = [] # list of (frame_pos, type) where type is 'flash' or 'scene_change'
        self.red_transitions = []
        
        self.has_flash_fail = False
        self.has_warning = False
        self.has_extended_fail = False
        
        self.lum_incidents = TotalFlashIncidents()
        self.red_incidents = TotalFlashIncidents()
        
        # NAB 2006: 5 second window for extended failure
        self.extended_window_frames = fps * 5
        self.near_failure_frames = [] # frames where we are "near failure" (>= 3 transitions in 1s)

    def update(self, frame_pos, lum_flash, red_flash, lum_scene_change, data):
        # Remove transitions older than 1 second
        one_sec_ago = frame_pos - self.fps
        self.lum_transitions = [t for t in self.lum_transitions if t[0] > one_sec_ago]
        self.red_transitions = [r for r in self.red_transitions if r[0] > one_sec_ago]
        
        if lum_flash:
            self.lum_transitions.append((frame_pos, 'flash'))
        if lum_scene_change:
            self.lum_transitions.append((frame_pos, 'scene_change'))
        if red_flash:
            self.red_transitions.append((frame_pos, 'red'))

        # Count transitions in last 1s
        # NAB 2006 Scene change modifier: if scene change occurs, max allowed transitions drops from 6 to 3
        # failure triggers on the 4th.
        
        has_scene_change = any(t[1] == 'scene_change' for t in self.lum_transitions)
        max_allowed = 3 if has_scene_change else 6
        
        num_lum = len(self.lum_transitions)
        num_red = len(self.red_transitions)
        
        data.luminance_transitions = num_lum
        data.red_transitions = num_red
        
        # NAB 2006: Flash rate > 3Hz means > 3 transitions per second (wait, usually 3Hz means 6 transitions per second)
        # But the prompt says "max allowed transitions drops from 6 to 3" which implies 3Hz = 6 transitions.
        # "Warning: Flash rate > 3 Hz, Flash area < 25%"
        # "Fail: Flash rate > 3 Hz, Flash area > 25%"
        
        # Actually 3Hz = 3 flashes = 6 transitions.
        # If scene change modifier drops it to 3 transitions, that's 1.5Hz.
        
        res_lum = FlashResult.Pass
        if num_lum > max_allowed:
            res_lum = FlashResult.FlashFail
            self.has_flash_fail = True
            self.lum_incidents.flash_fail_frames += 1
        elif num_lum > 3: # > 3 transitions in 1s is the "near failure" or warning zone (> 1.5Hz)
            res_lum = FlashResult.PassWithWarning
            self.has_warning = True
            self.lum_incidents.pass_with_warning_frames += 1
            
        res_red = FlashResult.Pass
        if num_red > 6: # Red flash rule doesn't mention scene change modifier in prompt
            res_red = FlashResult.FlashFail
            self.has_flash_fail = True
            self.red_incidents.flash_fail_frames += 1
        elif num_red > 3:
            res_red = FlashResult.PassWithWarning
            self.has_warning = True
            self.red_incidents.pass_with_warning_frames += 1

        data.luminance_frame_result = res_lum
        data.red_frame_result = res_red
        
        # Extended failure: >= 80% of frames near failure over any 5-second window
        is_near_failure = (num_lum > 3 or num_red > 3)
        self.near_failure_frames.append(is_near_failure)
        if len(self.near_failure_frames) > self.extended_window_frames:
            self.near_failure_frames.pop(0)
            
        if len(self.near_failure_frames) == self.extended_window_frames:
            ratio = sum(self.near_failure_frames) / self.extended_window_frames
            if ratio >= 0.8:
                self.has_extended_fail = True
                # Mark as extended fail if not already failed
                if data.luminance_frame_result == FlashResult.PassWithWarning:
                    data.luminance_frame_result = FlashResult.ExtendedFail
                    self.lum_incidents.extended_fail_frames += 1

class NAB2006Analyser(VideoAnalyser):
    def __init__(self, config=None):
        super().__init__(config)
        # NAB 2006 Rules
        # Luminance amplitude >= 20 cd/m² -> maps to 0.1 relative luminance
        # Flash area 25%
        self.config.luminance_flash_threshold = 0.1
        self.config.area_proportion = 0.25
        self.config.pattern_detection_enabled = True
        self.config.pattern_time_threshold = 0.5 # hazardous pattern for >= 0.5 seconds
        
    def analyse_video(self, source_video, output_json=False, progress_callback=None):
        video = cv2.VideoCapture(source_video)
        if not self._video_is_open(source_video, video):
            raise RuntimeError(f"Could not open video: {source_video}")

        try:
            self._init(source_video, output_json)
            # NAB 2006 tracker
            tracker = NAB2006TransitionTracker(self.video_info.fps)
            
            num_frames = 0
            all_frame_data = []
            non_pass_data = []
            
            ret, frame = video.read()
            while ret and frame is not None:
                time_ms = int(1000.0 * num_frames / self.video_info.fps)
                data = FrameData.create(num_frames + 1, time_ms)
                
                # We need to detect scene changes: if >= 80% of the image changes by >= 20 IRE
                # 20 IRE is approx 0.2 in relative luminance (0-1) or 0.2 * 255 = 51 in 8-bit.
                # IRIS works with sRGB.
                
                self._flash_detection.set_current_frame(frame)
                
                # Detect flash area and luminance diff manually or use IRIS
                lum_diff = self._flash_detection.luminance.frame_difference()
                lum_flash = False
                lum_scene_change = False
                red_flash = False
                
                if lum_diff is not None:
                    # Check flash (standard IRIS logic but simplified for NAB)
                    variation = np.count_nonzero(np.abs(lum_diff) >= self.config.luminance_flash_threshold)
                    area = variation / self._flash_detection.luminance.frame_size
                    data.luminance_flash_area = f"{area*100:.2f}%"
                    
                    avg_diff = self._flash_detection.luminance.avg_current_frame - self._flash_detection.luminance.avg_last_frame
                    if area >= self.config.area_proportion and abs(avg_diff) >= self.config.luminance_flash_threshold:
                         lum_flash = True
                    
                    # Scene change: >= 80% of image changes by >= 20 IRE (0.2)
                    variation_scene = np.count_nonzero(np.abs(lum_diff) >= 0.2)
                    if (variation_scene / self._flash_detection.luminance.frame_size) >= 0.8:
                        lum_scene_change = True
                        
                red_diff = self._flash_detection.red_saturation.frame_difference()
                if red_diff is not None:
                    # Red flash: highly saturated red, same area rule
                    variation_red = np.count_nonzero(np.abs(red_diff) >= self.config.red_flash_threshold)
                    area_red = variation_red / self._flash_detection.red_saturation.frame_size
                    data.red_flash_area = f"{area_red*100:.2f}%"
                    
                    avg_red_diff = self._flash_detection.red_saturation.avg_current_frame - self._flash_detection.red_saturation.avg_last_frame
                    if area_red >= self.config.area_proportion and abs(avg_red_diff) >= self.config.red_flash_threshold:
                        red_flash = True

                # Manually update IRIS internal states for next frame
                self._flash_detection.luminance.add_frame()
                self._flash_detection.red_saturation.add_frame()
                
                # Update our custom NAB tracker
                tracker.update(num_frames, lum_flash, red_flash, lum_scene_change, data)
                
                # Pattern detection
                if self._pattern_detection:
                    lum_frame = self._flash_detection.luminance.current_frame
                    if lum_frame is not None:
                        self._pattern_detection.check_frame(lum_frame, num_frames, data)

                if output_json:
                    all_frame_data.append(data)
                    if int(data.luminance_frame_result) > 0 or int(data.red_frame_result) > 0 or int(data.pattern_frame_result) > 0:
                        non_pass_data.append(data)

                num_frames += 1
                if progress_callback:
                    progress_callback(num_frames / self.video_info.frame_count * 100)
                
                ret, frame = video.read()

            # Build result
            result = Result()
            result.video_len = self.video_info.duration * 1000
            result.total_frames = self.video_info.frame_count
            
            if tracker.has_flash_fail or (self._pattern_detection and self._pattern_detection.is_fail) or tracker.has_extended_fail:
                result.overall_result = AnalysisResult.Fail
            elif tracker.has_warning:
                result.overall_result = AnalysisResult.PassWithWarning
            else:
                result.overall_result = AnalysisResult.Pass
                
            result.total_luminance_incidents = tracker.lum_incidents
            result.total_red_incidents = tracker.red_incidents
            
            if output_json:
                # Need to customize paths for NAB2006 to not overwrite EA Iris
                video_filename = Path(source_video).name
                results_dir = Path(self.config.results_path) / video_filename / "nab2006"
                results_dir.mkdir(parents=True, exist_ok=True)
                self._result_json_path = str(results_dir / "result.json")
                self._frame_data_json_path = str(results_dir / "frameData.json")
                self._serialize_results(result, all_frame_data, non_pass_data)
                
            return result
        finally:
            video.release()

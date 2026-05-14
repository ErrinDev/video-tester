import uuid
import threading
import concurrent.futures
import os
import json
import re
import sys
import io
import subprocess
import cv2
from pathlib import Path
from django.http import HttpResponse, JsonResponse
from django.shortcuts import render, get_object_or_404
from django.conf import settings
from .models import VideoAnalysis
from iris_pse_detection import VideoAnalyser, Configuration, AnalysisResult
from .nab2006 import NAB2006Analyser

db_lock = threading.Lock()


def extract_incident_media(analysis, details, non_pass_frames, incident_prefix=""):
    video_path = analysis.video_file.path
    incidents_dir = Path(settings.MEDIA_ROOT) / "incidents" / str(analysis.id)
    incidents_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    
    for i, incident in enumerate(details):
        start = incident['start_frame']
        end = incident['end_frame']
        
        frames_urls = []
        # Extract only flagged frames in the range
        for frame_num in range(start, end + 1):
            if frame_num not in non_pass_frames:
                continue
                
            output_name = f"{incident_prefix}incident_{i}_frame_{frame_num}.jpg"
            output_path = incidents_dir / output_name
            
            # OpenCV uses 0-based indexing. Iris seems to use 1-based.
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_num - 1))
            ret, frame = cap.read()
            if ret:
                cv2.imwrite(str(output_path), frame)
                frames_urls.append(f"{settings.MEDIA_URL}incidents/{analysis.id}/{output_name}")
        
        if frames_urls:
            incident['frames'] = frames_urls
            incident['media_type'] = 'frames'
    
    cap.release()

def run_analysis(analysis_id):
    analysis = VideoAnalysis.objects.get(id=analysis_id)
    analysis.status = 'RUNNING'
    analysis.progress = 0
    analysis.test_progress = {"EA Iris": 0, "Japanese/NAB 2006": 0}
    analysis.test_results = {}
    analysis.save()

    def task(analyser_class, test_name, prefix=""):
        res = run_single_test(analysis_id, analyser_class(), test_name, prefix=prefix)
        with db_lock:
            a = VideoAnalysis.objects.get(id=analysis_id)
            if a.test_results is None:
                a.test_results = {}
            a.test_results[test_name] = res
            
            # Update overall result (Fail > PassWithWarning > Pass)
            results_priority = {"Fail": 3, "PassWithWarning": 2, "Pass": 1}
            overall = "Pass"
            for t_name, t_res in a.test_results.items():
                if results_priority.get(t_res.get('overall_result'), 0) > results_priority.get(overall, 0):
                    overall = t_res.get('overall_result')
            
            a.overall_result = overall
            
            # Check if all tests are done
            if len(a.test_results) == 2:
                a.status = 'COMPLETED'
                a.progress = 100
                
                # Delete the video file after completion
                if a.video_file:
                    if os.path.exists(a.video_file.path):
                        os.remove(a.video_file.path)
            
            a.save()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(task, VideoAnalyser, "EA Iris"),
                executor.submit(task, NAB2006Analyser, "Japanese/NAB 2006", prefix="nab_")
            ]
            concurrent.futures.wait(futures)
            
            # If any future raised an exception, we should catch it here
            for future in futures:
                future.result() 

    except Exception as e:
        import traceback
        with db_lock:
            a = VideoAnalysis.objects.get(id=analysis_id)
            a.status = 'FAILED'
            a.results_json = {'error': str(e), 'traceback': traceback.format_exc()}
            
            # Delete the video file if it exists, even on failure
            if a.video_file:
                if os.path.exists(a.video_file.path):
                    os.remove(a.video_file.path)
            
            a.save()

def run_single_test(analysis_id, analyser, test_name, prefix=""):
    # We need to capture stdout to get progress percentage for Iris
    def update_progress(p):
        with db_lock:
            a = VideoAnalysis.objects.get(id=analysis_id)
            if not a.test_progress:
                a.test_progress = {}
            
            # Map test names to IDs consistent with frontend safeId
            # Frontend uses: testName.replace(/ /g, '-').replace(/\//g, '-')
            # But let's keep the keys as they are and let frontend handle it, 
            # OR we can store them as safe keys.
            # The current test names are "EA Iris" and "Japanese/NAB 2006".
            
            a.test_progress[test_name] = int(p)
            
            # Also update overall progress
            # EA Iris is 0-100, NAB is 0-100. Average them.
            vals = a.test_progress.values()
            if vals:
                avg = sum(vals) / 2.0 # Always divide by 2 since we have 2 tests
                a.progress = int(avg)
            
            a.save(update_fields=['progress', 'test_progress'])

    class ProgressTracker(io.TextIOBase):
        def __init__(self, original_stdout, update_cb):
            self.original_stdout = original_stdout
            self.update_cb = update_cb

        def write(self, s):
            self.original_stdout.write(s)
            match = re.search(r'(\d+)%', s)
            if match:
                progress = int(match.group(1))
                self.update_cb(progress)
            return len(s)

    original_stdout = sys.stdout
    sys.stdout = ProgressTracker(original_stdout, update_progress)
    
    try:
        a = VideoAnalysis.objects.get(id=analysis_id)
        result = analyser.analyse_video(a.video_file.path, output_json=True, progress_callback=update_progress)
    finally:
        sys.stdout = original_stdout

    overall_result = AnalysisResult(result.overall_result).name
    
    # Process JSON results
    a = VideoAnalysis.objects.get(id=analysis_id)
    video_filename = os.path.basename(a.video_file.path)
    if prefix: # NAB 2006 uses a subfolder in my implementation
         json_path = Path("Results") / video_filename / "nab2006" / "frameData.json"
    else:
         json_path = Path("Results") / video_filename / "frameData.json"
    
    details = []
    non_pass_frames = set()
    if json_path.exists():
        with open(json_path, 'r') as f:
            frame_data = json.load(f)
            non_pass = frame_data.get('NonPassFrameData', [])
            if non_pass:
                current_incident = None
                for data in non_pass:
                    frame_num = data.get('Frame')
                    non_pass_frames.add(frame_num)
                    res_lum = data.get('LuminanceFrameResult', 0)
                    res_red = data.get('RedFrameResult', 0)
                    res_pat = data.get('PatternFrameResult', 0)
                    
                    max_res = max(res_lum, res_red, res_pat)
                    res_type = "Warning" if max_res == 1 else "Failure"
                    
                    if current_incident and frame_num == current_incident['end_frame'] + 1 and res_type == current_incident['res_type']:
                        current_incident['end_frame'] = frame_num
                    else:
                        if current_incident:
                            details.append(current_incident)
                        current_incident = {
                            'start_frame': frame_num,
                            'end_frame': frame_num,
                            'res_type': res_type,
                            'type': 'Incident'
                        }
                if current_incident:
                    details.append(current_incident)

    extract_incident_media(a, details, non_pass_frames, incident_prefix=prefix)

    return {
        'overall_result': overall_result,
        'details': details,
        'video_len': result.video_len / 1000.0,
        'total_frames': result.total_frames,
        'total_luminance_incidents': result.total_luminance_incidents.pass_with_warning_frames + result.total_luminance_incidents.total_failed_frames,
        'total_red_incidents': result.total_red_incidents.pass_with_warning_frames + result.total_red_incidents.total_failed_frames,
    }


class pages:
    def root(request):
        return render(request, 'index.html')

    def results(request, uuid):
        analysis = get_object_or_404(VideoAnalysis, id=uuid)
        return render(request, 'results.html', {'analysis': analysis})

    def not_found(request):
        return HttpResponse("404 Not Found", status=404)

    def privacy(request):
        return render(request, 'privacy.html')

    def terms(request):
        return render(request, 'tos.html')
    
    def analysis_status(request, uuid):
        analysis = get_object_or_404(VideoAnalysis, id=uuid)
        return JsonResponse({
            'status': analysis.status,
            'progress': analysis.progress,
            'test_progress': analysis.test_progress,
            'test_results': analysis.test_results,
            'overall_result': analysis.overall_result
        })


class api1:
    def process_video(request):
        if request.method == 'POST':
            video_file = request.FILES.get('video')
            if not video_file:
                return JsonResponse({'error': 'No video file provided'}, status=400)
            
            analysis = VideoAnalysis.objects.create(video_file=video_file)
            
            # Start analysis in a separate thread to not block the request
            # In a production app, use Celery or similar.
            threading.Thread(target=run_analysis, args=(analysis.id,)).start()

            # Trigger automatic cleanup of old results
            from django.core import management
            threading.Thread(target=management.call_command, args=('cleanup_old_results',)).start()
            
            return JsonResponse({'uuid': str(analysis.id)})
        return HttpResponse("API endpoint not complete yet (app.api.process_video)", status=405)
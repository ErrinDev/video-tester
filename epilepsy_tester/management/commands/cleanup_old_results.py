import os
import shutil
from datetime import timedelta
from django.core.management.base import BaseCommand
from django.utils import timezone
from django.conf import settings
from pathlib import Path
from epilepsy_tester.models import VideoAnalysis

class Command(BaseCommand):
    help = 'Deletes video analysis results and flagged frames older than 30 days.'

    def handle(self, *args, **options):
        one_month_ago = timezone.now() - timedelta(days=30)
        old_analyses = VideoAnalysis.objects.filter(created_at__lt=one_month_ago)
        
        count = old_analyses.count()
        self.stdout.write(f"Found {count} analyses older than 30 days.")
        
        for analysis in old_analyses:
            # 1. Remove flagged frames in media/incidents/<uuid>
            incident_dir = settings.MEDIA_ROOT / 'incidents' / str(analysis.id)
            if incident_dir.exists() and incident_dir.is_dir():
                self.stdout.write(f"Deleting incident directory: {incident_dir}")
                shutil.rmtree(incident_dir)
            
            # 2. Remove JSON results in Results/<video_filename>
            # Note: We don't store the video filename directly in the model, 
            # but it was used in run_single_test to save JSON results.
            # However, when the video was uploaded, it might have been renamed by Django.
            # If the video file is already deleted, we might not know its original name easily
            # if we didn't store it.
            # Let's check if we can find it from results_json or if we should have stored it.
            
            # Looking at app.py:
            # video_filename = os.path.basename(a.video_file.path)
            # json_path = Path("Results") / video_filename / "frameData.json"
            
            # Since the video file is deleted immediately after test, a.video_file.path might still 
            # point to where it was.
            if analysis.video_file:
                video_filename = os.path.basename(analysis.video_file.name)
                results_dir = Path("Results") / video_filename
                if results_dir.exists() and results_dir.is_dir():
                    self.stdout.write(f"Deleting results directory: {results_dir}")
                    shutil.rmtree(results_dir)

            # 3. Delete the database record
            analysis.delete()
            
        self.stdout.write(self.style.SUCCESS(f"Successfully deleted {count} old analyses."))

from django.db import models
import uuid

class VideoAnalysis(models.Model):
    STATUS_CHOICES = [
        ('PENDING', 'Pending'),
        ('RUNNING', 'Running'),
        ('COMPLETED', 'Completed'),
        ('FAILED', 'Failed'),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    video_file = models.FileField(upload_to='videos/')
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='PENDING')
    progress = models.IntegerField(default=0)
    overall_result = models.CharField(max_length=50, blank=True, null=True)
    results_json = models.JSONField(blank=True, null=True) # Store detailed results
    test_results = models.JSONField(blank=True, null=True) # Store results for multiple tests
    test_progress = models.JSONField(default=dict, blank=True) # Store progress per test
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Analysis {self.id} - {self.status}"

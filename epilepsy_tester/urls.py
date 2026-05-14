"""
URL configuration for epilepsy_tester project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/6.0/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from django.conf import settings
from django.conf.urls.static import static
from . import app

#handler404 = 'app.pages.not_found'
urlpatterns = [
    path('', app.pages.root, name='Epilepsy Tester'),
    path('results/<uuid:uuid>', app.pages.results, name='Results'),
    path('privacy/', app.pages.privacy, name='Privacy Policy'),
    path('terms/', app.pages.terms, name='Terms Of Service'),

    path('api/v1/process_video/', app.api1.process_video),
    path('api/v1/analysis_status/<uuid:uuid>/', app.pages.analysis_status, name='Analysis Status'),

    path('djadmin/', admin.site.urls),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

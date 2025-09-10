from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("register/", views.register_view, name="register"),
    path("mark/", views.mark_view, name="mark"),
    path("attendance/", views.attendance_view, name="attendance"),
    path("train/", views.train_view, name="train"),
    path("download/", views.download_csv, name="download_csv"),
    path("clear/", views.clear_attendance, name="clear_attendance"),

]

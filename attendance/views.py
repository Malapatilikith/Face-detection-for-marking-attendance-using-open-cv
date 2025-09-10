from django.shortcuts import render
from django.conf import settings
from django.http import HttpResponse, FileResponse
from .utils import register_face, mark_attendance, train_recognizer
from .models import Student
import os

def home(request):
    return render(request, "home.html")

def register_view(request):
    msg = ""
    if request.method == "POST":
        name = request.POST.get("name")
        roll_no = request.POST.get("roll_no")
        success, info = register_face(name, roll_no)
        msg = info
    return render(request, "register.html", {"msg": msg})

def mark_view(request):
    msg = ""
    if request.method == "POST":
        ok, info = mark_attendance()
        msg = info
    return render(request, "mark.html", {"msg": msg})

def attendance_view(request):
    students = Student.objects.all()
    return render(request, "attendance.html", {"students": students})

def train_view(request):
    ok = train_recognizer()
    msg = "Trained successfully!" if ok else "No data to train"
    return HttpResponse(msg)

def download_csv(request):
    path = os.path.join(settings.MEDIA_ROOT, "attendance.csv")
    if os.path.exists(path):
        return FileResponse(open(path, "rb"), as_attachment=True, filename="attendance.csv")
    return HttpResponse("No attendance recorded yet.")

def clear_attendance(request):
    from django.conf import settings
    import os

    attendance_path = os.path.join(settings.MEDIA_ROOT, "attendance.csv")
    if os.path.exists(attendance_path):
        os.remove(attendance_path)
        msg = "✅ Attendance data cleared!"
    else:
        msg = "⚠️ No attendance file found."
    return render(request, "home.html", {"msg": msg, "students": Student.objects.all()})

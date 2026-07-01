# Face Recognition Module - AI Physical Receptionist

A production-quality real-time face recognition module using OpenCV, InsightFace, FastAPI, and SQLite.

## Project Structure

```text
face-recognition/
│
├── app/
│   ├── main.py            # FastAPI Application Entrypoint & Lifespan
│   ├── camera.py          # OpenCV Video Capture & Real-time Overlay Loop
│   ├── detector.py        # InsightFace Detector Integration
│   ├── recognizer.py      # Embedding Comparison & Similarity Search
│   ├── database.py        # SQLite Database Manager
│   ├── models.py          # Pydantic Schemas
│   ├── config.py          # Pydantic Settings Config
│   ├── utils.py           # General Helpers & Cosine Similarity Function
│   ├── pose_capture.py    # [NEW] Guided registration pose captures and checks
│   └── registration.py    # [NEW] Averaging embeddings and console prompting
│
├── embeddings/            # Locally stored NumPy embeddings (.npy)
│
├── requirements.txt       # Dependencies
│
├── register_mock_employee.py # Helper script to seed database & embeddings
├── delete_employee.py      # [NEW] Helper script to delete employee & embedding
│
└── README.md              # Documentation
```

## Features
- **Real-Time Webcam stream** via OpenCV showing face detection and recognition overlays.
- **Frame-skipping recognition** (runs recognition every `RECOGNITION_INTERVAL_FRAMES` to maximize performance).
- **Runtime Guided Face Registration**: When an unknown face is detected, the UI prompts the user to press `Y` on the keyboard to start a guided capture sequence for 6 poses (Look Straight, Turn Left, Turn Right, Look Up, Look Down, Smile).
- **Automatic Pose Verification**: Validates face detection confidence, reject blur using Laplacian variance, and spaces captures by a 2-second cooldown.
- **Representative Embedding Generation**: Averages all 6 pose embeddings into a single representative embedding.
- **Console Registration Prompts**: Prompt for Employee ID and Name on terminal, with duplicate validation and optional overwrite.
- **Normalized DB Schema**: Automatically migrates to dual-table schema `employees` and `embeddings`.
- **FastAPI HTTP Endpoints**:
  - `POST /recognize`: Recognize a face from an uploaded image.
  - `POST /register`: Register employee info.
  - `GET /employees`: Retrieve all registered employees.

---

## Setup & Installation

### 1. Prerequisites
- **Python 3.11+**
- A working webcam (if running camera loop).
- C++ build tools (required for compiles of some InsightFace dependencies).

### 2. Create Virtual Environment
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Guided Face Registration

1. Run the application:
   ```bash
   uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```
2. When the system shows **"I don't recognize you. Press Y on keyboard to register"** at the bottom of the screen, press `Y` on your keyboard (with the OpenCV window in focus).
3. The system will guide you through the following poses on-screen:
   - **Look Straight...**
   - **Turn Left...**
   - **Turn Right...**
   - **Look Up...**
   - **Look Down...**
   - **Smile...**
4. Once completed, look at your terminal/console and enter the requested employee details:
   - **Employee ID** (e.g. `EMP001`)
   - **Employee Name** (e.g. `Vikash`)
5. If the Employee ID already exists, the system will ask if you want to overwrite it.

---

## API Endpoints

### 1. Health Check
`GET /health`

**Sample Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### 2. Face Recognition
`POST /recognize`

Send an image via `multipart/form-data` file upload.

**Using cURL:**
```bash
curl -X POST "http://127.0.0.1:8000/recognize" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@path/to/test_image.jpg"
```

**Success Response (Recognized):**
```json
{
  "recognized": true,
  "employeeId": "EMP001",
  "employeeName": "Vikash",
  "confidence": 0.85
}
```

### 3. Employee Registration
`POST /register`

**Body:**
```json
{
  "employeeId": "EMP001",
  "employeeName": "Vikash"
}
```

**Response:**
```json
{
  "status": "success",
  "employeeId": "EMP001"
}
```

### 4. Get Employees
`GET /employees`

**Response:**
```json
[
  {
    "employeeId": "EMP001",
    "employeeName": "Vikash",
    "embeddingPath": "embeddings/EMP001.npy",
    "registeredAt": "2026-07-01 07:46:12"
  }
]
```

### 5. Delete Employee
`DELETE /employees/{employee_id}`

**Response:**
```json
{
  "status": "success",
  "message": "Employee EMP001 deleted."
}
```

### 6. Attendance Check-In
`POST /attendance/checkin`

**Body:**
```json
{
  "employeeId": "EMP001",
  "confidence": 0.96
}
```

**Response:**
```json
{
  "status": "success",
  "message": "Attendance Marked",
  "checkIn": "09:03 AM"
}
```

### 7. Attendance Check-Out
`POST /attendance/checkout`

**Body:**
```json
{
  "employeeId": "EMP001"
}
```

**Response:**
```json
{
  "status": "success",
  "message": "Checkout Recorded",
  "checkOut": "05:30 PM"
}
```

### 8. Get Today's Attendance
`GET /attendance/today`

**Response:**
```json
[
  {
    "id": 1,
    "employeeId": "EMP001",
    "employeeName": "Vikash",
    "attendanceDate": "2026-07-01",
    "checkIn": "09:03 AM",
    "checkOut": null,
    "status": "Present",
    "device": "Webcam",
    "confidence": 0.96,
    "createdAt": "2026-07-01 07:58:12"
  }
]
```

### 9. Get Employee Attendance History
`GET /attendance/{employeeId}`

**Response:**
```json
[
  {
    "id": 1,
    "employeeId": "EMP001",
    "employeeName": "Vikash",
    "attendanceDate": "2026-07-01",
    "checkIn": "09:03 AM",
    "checkOut": "05:30 PM",
    "status": "Present",
    "device": "Webcam",
    "confidence": 0.96,
    "createdAt": "2026-07-01 07:58:12"
  }
]
```

### 10. Dashboard Metrics
`GET /dashboard`

**Response:**
```json
{
  "todayPresentCount": 1,
  "todayAbsentCount": 1,
  "lateCount": 0,
  "registeredEmployees": 2,
  "todayVisitors": 1
}
```

---

## Attendance Flow & Business Rules
1. **Auto Check-In**: When the webcam detects a known employee, the camera loop automatically triggers a check-in in the backend.
2. **Duplicate Prevention**: SQLite has a `UNIQUE(employee_id, attendance_date)` constraint, ensuring only one check-in record is created per employee per day.
3. **Thresholding**:
   - Checks-ins before `LATE_THRESHOLD` (default `09:00`) mark as `Present`.
   - Checks-ins between `LATE_THRESHOLD` and `HALF_DAY_THRESHOLD` (default `12:00`) mark as `Late`.
   - Checks-ins after `HALF_DAY_THRESHOLD` mark as `Half Day`.
4. **Visual Banners**:
   - **Green Banner**: Just checked-in during this session.
   - **Blue Banner**: Already checked-in today.
   - **Red Banner**: Unknown person.

---

## Database Schemas

### Employees Table
- `id` (INTEGER PRIMARY KEY AUTOINCREMENT)
- `employee_id` (TEXT UNIQUE)
- `employee_name` (TEXT)
- `registered_at` (DATETIME)

### Embeddings Table
- `id` (INTEGER PRIMARY KEY AUTOINCREMENT)
- `employee_id` (TEXT UNIQUE, FOREIGN KEY)
- `embedding_path` (TEXT)

### Attendance Table
- `id` (INTEGER PRIMARY KEY AUTOINCREMENT)
- `employee_id` (TEXT, FOREIGN KEY)
- `attendance_date` (TEXT)
- `check_in` (TEXT)
- `check_out` (TEXT)
- `status` (TEXT)
- `device` (TEXT)
- `confidence` (REAL)
- `created_at` (DATETIME)

---

## Deleting an Employee

To delete an employee, their SQLite record, and their associated face embedding file, you can use either the REST API or the provided script:

```bash
python delete_employee.py <employee_id>
# Example:
python delete_employee.py EMP001
```

---

## Configuration Settings

You can override defaults in `app/config.py` by creating a `.env` file in the project root:

```env
CAMERA_INDEX=0
SIMILARITY_THRESHOLD=0.40
BLUR_THRESHOLD=100.0
DETECTION_THRESHOLD=0.60
POSE_DELAY_SECONDS=2.0
LATE_THRESHOLD=09:00
HALF_DAY_THRESHOLD=12:00
MODEL_NAME=buffalo_l
RECOGNITION_INTERVAL_FRAMES=15
```

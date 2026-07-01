import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).resolve().parent))

from app.database import DatabaseManager

def delete_emp(employee_id: str):
    db_manager = DatabaseManager()
    success = db_manager.delete_employee(employee_id)
    if success:
        print(f"Successfully deleted employee {employee_id} and their embedding file!")
    else:
        print(f"Failed to delete employee {employee_id}. Ensure the ID is correct and exists.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python delete_employee.py <employee_id>")
        sys.exit(1)
        
    emp_id = sys.argv[1]
    delete_emp(emp_id)

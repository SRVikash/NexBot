import sqlite3
import logging
from typing import Generator, List, Dict, Any, Optional
from app.config import settings

logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, db_path: str = str(settings.DATABASE_PATH)):
        self.db_path = db_path
        self.initialize_database()

    def get_connection(self) -> sqlite3.Connection:
        """Returns a connection to the SQLite database."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize_database(self) -> None:
        """Creates the employees and embeddings tables if they do not exist, and handles schema updates."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                # Check table info for employees
                cursor.execute("PRAGMA table_info(employees)")
                columns = {row['name'] for row in cursor.fetchall()}
                
                # If database exists but lacks registered_at, it's the old schema
                if columns and 'registered_at' not in columns:
                    logger.info("Migrating old database schema to normalized schema...")
                    cursor.execute("SELECT employee_id, employee_name, embedding_path FROM employees")
                    old_records = cursor.fetchall()
                    
                    conn.execute("DROP TABLE employees")
                    self._create_tables(conn)
                    
                    for row in old_records:
                        conn.execute(
                            "INSERT INTO employees (employee_id, employee_name) VALUES (?, ?)",
                            (row['employee_id'], row['employee_name'])
                        )
                        conn.execute(
                            "INSERT INTO embeddings (employee_id, embedding_path) VALUES (?, ?)",
                            (row['employee_id'], row['embedding_path'])
                        )
                else:
                    self._create_tables(conn)
                conn.commit()
            logger.info("Database initialized successfully.")
        except sqlite3.Error as e:
            logger.error(f"Failed to initialize database: {e}")
            raise

    def _create_tables(self, conn: sqlite3.Connection) -> None:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS employees (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT UNIQUE NOT NULL,
            employee_name TEXT NOT NULL,
            registered_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT UNIQUE NOT NULL,
            embedding_path TEXT NOT NULL,
            FOREIGN KEY (employee_id) REFERENCES employees(employee_id) ON DELETE CASCADE
        );
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT NOT NULL,
            attendance_date TEXT NOT NULL,
            check_in TEXT NOT NULL,
            check_out TEXT,
            status TEXT NOT NULL DEFAULT 'Present',
            device TEXT,
            confidence REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(employee_id, attendance_date),
            FOREIGN KEY(employee_id) REFERENCES employees(employee_id) ON DELETE CASCADE
        );
        """)

    def get_all_employees(self) -> List[Dict[str, Any]]:
        """Retrieves all registered employees from the database."""
        query = """
        SELECT e.employee_id, e.employee_name, emb.embedding_path, e.registered_at
        FROM employees e
        LEFT JOIN embeddings emb ON e.employee_id = emb.employee_id
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query)
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as e:
            logger.error(f"Error fetching employees: {e}")
            return []

    def get_employee(self, employee_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a single employee by their ID."""
        query = """
        SELECT e.employee_id, e.employee_name, emb.embedding_path, e.registered_at
        FROM employees e
        LEFT JOIN embeddings emb ON e.employee_id = emb.employee_id
        WHERE e.employee_id = ?
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, (employee_id,))
                row = cursor.fetchone()
                return dict(row) if row else None
        except sqlite3.Error as e:
            logger.error(f"Error fetching employee {employee_id}: {e}")
            return None

    def add_employee(self, employee_id: str, employee_name: str, embedding_path: str) -> bool:
        """Adds or updates a new employee and their embedding path."""
        query_emp = """
        INSERT INTO employees (employee_id, employee_name)
        VALUES (?, ?)
        ON CONFLICT(employee_id) DO UPDATE SET employee_name=excluded.employee_name
        """
        query_emb = """
        INSERT INTO embeddings (employee_id, embedding_path)
        VALUES (?, ?)
        ON CONFLICT(employee_id) DO UPDATE SET embedding_path=excluded.embedding_path
        """
        try:
            with self.get_connection() as conn:
                conn.execute(query_emp, (employee_id, employee_name))
                conn.execute(query_emb, (employee_id, embedding_path))
                conn.commit()
            logger.info(f"Employee {employee_name} ({employee_id}) saved in database.")
            return True
        except sqlite3.Error as e:
            logger.error(f"Error inserting employee: {e}")
    def delete_employee(self, employee_id: str) -> bool:
        """Deletes an employee, their database records, and their embedding file."""
        emp = self.get_employee(employee_id)
        if not emp:
            logger.warning(f"Employee {employee_id} not found to delete.")
            return False
        
        emb_path_str = emp.get("embedding_path")
        if emb_path_str:
            from pathlib import Path
            from app.config import settings
            path = Path(emb_path_str)
            if not path.is_absolute():
                path = settings.BASE_DIR / path
            try:
                if path.exists():
                    path.unlink()
                    logger.info(f"Deleted embedding file at {path}")
            except Exception as e:
                logger.error(f"Failed to delete embedding file {path}: {e}")

        try:
            with self.get_connection() as conn:
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("DELETE FROM employees WHERE employee_id = ?", (employee_id,))
                conn.commit()
            logger.info(f"Employee {employee_id} deleted from database.")
            return True
        except sqlite3.Error as e:
            logger.error(f"Error deleting employee {employee_id}: {e}")
            return False

# Dependency injection helper
def get_db() -> Generator[DatabaseManager, None, None]:
    db = DatabaseManager()
    try:
        yield db
    finally:
        pass

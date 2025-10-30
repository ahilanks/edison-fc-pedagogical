import os
import pyodbc
from dotenv import load_dotenv
from azure.storage.blob import BlobServiceClient
import uuid
from datetime import datetime, timezone, timedelta

load_dotenv()

# ---------------------------------------------------------------------------
# Rate-limiting helpers (user_counts table)
# ---------------------------------------------------------------------------


def _get_bucket_start(bucket_type: str) -> datetime:
    """Return the start timestamp (UTC) for the current bucket."""

    now = datetime.now(timezone.utc)
    bucket_type = bucket_type.lower()

    if bucket_type == "minute":
        return now.replace(second=0, microsecond=0)
    if bucket_type == "hour":
        return now.replace(minute=0, second=0, microsecond=0)
    if bucket_type == "day":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)

    raise ValueError(f"Unsupported bucket_type: {bucket_type}")


def increment_user_message_count(user_id: str, *, bucket_type: str = "minute") -> int | None:
    """Atomically increment the user_messages counter.

    Returns the **new** count for the bucket or ``None`` if an error occurred.
    """

    bucket_start = _get_bucket_start(bucket_type)

    cnxn = get_db_connection()
    if cnxn is None:
        return None

    cursor = cnxn.cursor()
    try:
        # 1) Attempt to update an existing bucket row
        cursor.execute(
            """
            UPDATE user_query_counts
            SET count = count + 1
            OUTPUT INSERTED.count
            WHERE user_id = ? AND bucket_type = ? AND bucket_start = ?
            """,
            user_id,
            bucket_type,
            bucket_start,
        )

        row = cursor.fetchone()
        if row:
            return int(row[0])

        # 2) No existing bucket – insert a new one with count = 1
        cursor.execute(
            """
            INSERT INTO user_query_counts (user_id, bucket_type, bucket_start, count, created_at)
            VALUES (?, ?, ?, 1, ?)
            """,
            user_id,
            bucket_type,
            bucket_start,
            datetime.now(timezone.utc),
        )
        return 1
    except Exception as e:
        print(f"Failed to increment user message count: {e}")
        return None
    finally:
        cursor.close()
        cnxn.close()


def prune_old_user_counts(*, older_than_days: int = 1) -> None:
    """Delete user_counts rows that are older than the specified threshold."""

    threshold = datetime.now(timezone.utc) - timedelta(days=older_than_days)
    cnxn = get_db_connection()
    if cnxn is None:
        return

    cursor = cnxn.cursor()
    try:
        cursor.execute(
            "DELETE FROM user_query_counts WHERE bucket_start < ?", threshold
        )
        cnxn.commit()
    except Exception as e:
        print(f"Failed to prune user_counts: {e}")
    finally:
        cursor.close()
        cnxn.close()


def get_db_connection():
    """Establishes a connection to the Azure SQL database."""
    server = os.getenv('DB_SERVER')
    database = os.getenv('DB_DATABASE')
    username = os.getenv('DB_USERNAME')
    password = os.getenv('DB_PASSWORD')
    driver = '{ODBC Driver 18 for SQL Server}'
    
    connection_string = (
        f"DRIVER={driver};"
        f"SERVER=tcp:{server},1433;"
        f"DATABASE={database};"
        f"UID={username};"
        f"PWD={password};"
        f"Encrypt=yes;"
        f"TrustServerCertificate=no;"
    )
    
    try:
        cnxn = pyodbc.connect(connection_string, autocommit=True)
        print("Database connection successful")
        return cnxn
    except pyodbc.Error as ex:
        sqlstate = ex.args[0]
        print(f"Database connection error: {sqlstate}")
        return None

# ---------------------------------------------------------------------------
# Course helpers
# ---------------------------------------------------------------------------


def get_course_id_by_code(course_code: str) -> str | None:
    """Look up the UUID primary key for the given course_code.

    Returns ``None`` if the course is not found or on error.
    """

    cnxn = get_db_connection()
    if cnxn is None:
        return None

    cursor = cnxn.cursor()
    try:
        cursor.execute("SELECT course_id FROM courses WHERE course_code = ?", course_code)
        row = cursor.fetchone()
        if row:
            return str(row[0])
        return None
    except Exception as e:
        print(f"Failed to fetch course_id for {course_code}: {e}")
        return None
    finally:
        cursor.close()
        cnxn.close()


def upload_image_to_blob(image_data):
    """Uploads an image to Azure Blob Storage and returns the URL."""
    connect_str = os.getenv('AZURE_STORAGE_CONNECTION_STRING')
    container_name = os.getenv('AZURE_BLOB_CONTAINER_NAME')
    
    if not connect_str or not container_name:
        print("Azure Storage credentials not found.")
        return None
    
    blob_service_client = BlobServiceClient.from_connection_string(connect_str)
    blob_name = f"image_{uuid.uuid4()}.png"
    blob_client = blob_service_client.get_blob_client(container=container_name, blob=blob_name)
    
    try:
        blob_client.upload_blob(image_data, blob_type="BlockBlob")
        return blob_client.url
    except Exception as e:
        print(f"Image upload failed: {e}")
        return None

import os
import re
import ast
import json
import base64
import logging
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from dotenv import load_dotenv
from xml.sax.saxutils import unescape
import uuid
from datetime import datetime

from utils import (
    ocr_process_input,
    process_conversation_search,
    xml_to_markdown,
    log_blob,
    log_local,
    reply_to_ed,
    delete_comment
)
from fc.fc_agent import ToolCallingAgent
from database import get_db_connection, upload_image_to_blob, increment_user_message_count, get_course_id_by_code

# from apscheduler.schedulers.background import BackgroundScheduler
# from poll import run

# scheduler = BackgroundScheduler()
# scheduler.add_job(run, 'interval', hours=1)
# scheduler.start()

logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

app = Flask(__name__)
CORS(app)
load_dotenv("backend/edison-fc/keys/.env")

def load_course_config(course: str) -> None:
    global prompts
    if 'ds100' in course:
        import prompts.ds100_multiturn_prompts as prompts
        course = 'ds100'
    elif 'ds8' in course:
        import prompts.ds8_multiturn_prompts as prompts
        course = 'ds8'
    elif 'cs61a' in course:
        import prompts.cs61a_multiturn_prompts as prompts
        course = 'cs61a'
    else:
        logger.error(f"Unsupported course: {course}")
        raise ValueError(f"Unsupported course: {course}")
    load_dotenv(f'backend/edison-fc/configs/{course}.env', override=True)

def get_env_list(key: str) -> list:
    return ast.literal_eval(os.getenv(key, '[]'))

def log_turn(session_id, user_id, question, response, question_image=None, response_image=None):
    """Logs a conversational turn to the database and returns the generated turn_id."""

    question_image_url = upload_image_to_blob(question_image) if question_image else None
    response_image_url = upload_image_to_blob(response_image) if response_image else None

    cnxn = get_db_connection()
    if not cnxn:
        return None

    cursor = cnxn.cursor()
    try:
        cursor.execute(
            """
            INSERT INTO turns (session_id, user_id, question, response, question_image_url, response_image_url)
            OUTPUT inserted.turn_id
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            session_id,
            user_id,
            question,
            response,
            question_image_url,
            response_image_url,
        )

        # pyodbc >= 4.0.35 supports fetchval which directly returns the first column of the first row
        try:
            turn_id = cursor.fetchval()
        except AttributeError:
            # Fall back if using an older pyodbc version
            turn_id = cursor.fetchone()[0]

        cnxn.commit()
        return turn_id
    except Exception as e:
        logger.error(f"Database logging error: {e}")
        return None
    finally:
        cursor.close()
        cnxn.close()

# --- helpers -------------------------------------------------

def ensure_session(session_id: str, user_id: str, course_id: str | None, title: str):
    """Ensure a row exists in the sessions table for the given session_id.

    If the session does not exist yet, it will be created. Returns True if a new
    session was inserted, False if it already existed or on failure.
    """

    cnxn = get_db_connection()
    if not cnxn:
        return False

    cursor = cnxn.cursor()
    try:
        cursor.execute("SELECT course_id, title FROM sessions WHERE session_id = ?", session_id)
        existing = cursor.fetchone()
        if existing:
            # If the row exists but course_id is missing and we now have it, update.
            new_values = False
            if not existing[0] and course_id:
                cursor.execute(
                    "UPDATE sessions SET course_id = ? WHERE session_id = ?",
                    course_id,
                    session_id,
                )
                new_values = True

            # Update title if it's still generic and we have a better one
            if existing[1] and existing[1].lower().startswith("chat session") and title and not title.lower().startswith("chat session"):
                cursor.execute(
                    "UPDATE sessions SET title = ? WHERE session_id = ?",
                    title,
                    session_id,
                )
                new_values = True

            if new_values:
                cnxn.commit()
            return False

        cursor.execute(
            """
            INSERT INTO sessions (session_id, user_id, title, created_at, course_id)
            VALUES (?, ?, ?, ?, ?)
            """,
            session_id,
            user_id,
            title,
            datetime.utcnow(),
            course_id,
        )
        cnxn.commit()
        return True
    except Exception as e:
        logger.error(f"Failed to ensure session exists: {e}")
        return False
    finally:
        cursor.close()
        cnxn.close()

@app.route("/", methods=["POST"])
def edison_fc():
    if request.headers.get("Authorization") != os.getenv("API_KEY"):
        logger.warning("Unauthorized access attempt")
        return jsonify(error="Unauthorized"), 401

    if 'multipart/form-data' in request.content_type:
        input_dict = request.form.to_dict()
        if 'question_image' in request.files:
            image_file = request.files['question_image']
            input_dict['question_image_mimetype'] = image_file.mimetype
            input_dict['question_image'] = image_file.read()
    else:
        input_dict = request.json or {}
    
    logger.info("Received input: %s", {k: v[:100] + '...' if isinstance(v, str) and len(v) > 100 else v for k, v in input_dict.items()})

    # -------------------------------------------------------------------
    # Simple per-minute rate limiting
    # -------------------------------------------------------------------
    user_id_for_rl = input_dict.get("user_id", "anonymous")
    max_per_minute = int(os.getenv("MAX_MSGS_PER_MINUTE", "20"))
    new_count = increment_user_message_count(user_id_for_rl, bucket_type="minute")
    if new_count is None:
        logger.warning("Rate-limit counter failed – proceeding without enforcement")
    elif new_count > max_per_minute:
        logger.info("User %s exceeded rate limit: %s > %s", user_id_for_rl, new_count, max_per_minute)
        return jsonify(error="Rate limit exceeded. Please slow down."), 429

    course = input_dict.get("course")
    if not course:
        logger.error("Bad Request: No course specified")
        return jsonify(error="Bad Request: No course specified"), 400
    logger.info("Course: %s", course)
    load_course_config(course)

    fields = ["thread_title", "category", "subcategory", "subsubcategory"]
    metadata = [input_dict.get(f, "") for f in fields]
    metadata_str = " | ".join(f"{f}: {val}" for f, val in zip(fields, metadata) if val)
    logger.info("Metadata string: %s", metadata_str)

    conversation_history = input_dict.get("conversation_history")
    if isinstance(conversation_history, str):
        try:
            conversation_history = json.loads(conversation_history)
        except json.JSONDecodeError:
            logger.error("Failed to decode conversation_history JSON string.")
            conversation_history = []

    document_content = ""
    if 'question_image' in input_dict and isinstance(input_dict['question_image'], bytes):
        image_bytes = input_dict['question_image']
        mime_type = input_dict.get('question_image_mimetype', 'image/png')
        base64_encoded_data = base64.b64encode(image_bytes).decode('utf-8')
        document_content = f"data:{mime_type};base64,{base64_encoded_data}"

    # -------------------------------------------------------------------
    # If the user explicitly selected a course document, load its content and
    # force it into the current turn as context so the agent must reference it.
    # -------------------------------------------------------------------

    selected_document = input_dict.get("selected_document")
    if selected_document:
        try:
            from azure.storage.blob import BlobServiceClient
            blob_service_client = BlobServiceClient.from_connection_string(os.getenv('AZURE_STORAGE_CONNECTION_STRING'))
            container_client = blob_service_client.get_container_client(os.getenv('AZURE_BLOB_CONTAINER_NAME'))
            blob_path = f"docs_manual/{course}/{selected_document}"
            blob_client = container_client.get_blob_client(blob_path)
            if blob_client.exists():
                doc_bytes = blob_client.download_blob().readall()
                document_content = doc_bytes.decode('utf-8', errors='replace')
            else:
                logger.warning(f"Selected document not found: {blob_path}")
        except Exception as e:
            logger.error(f"Error retrieving selected document: {e}")

    current_turn = {
        "user_role": "student",
        "text": input_dict.get("question", ""),
        "document": document_content
    }
    conversation_history.append(current_turn)

    processed_conversation = ocr_process_input(
        metadata=metadata_str,
        conversation_history=conversation_history
    )
    logger.info("Processed conversation: %s", processed_conversation)

    processed_conversation_search = process_conversation_search(
        processed_conversation=processed_conversation,
        prompt_summarize=prompts.get_summarize_conversation_prompt(processed_conversation[:-1])
    )
    logger.info("Processed conversation for search: %s", processed_conversation_search)

    query = processed_conversation_search
    agent = ToolCallingAgent(course=course, model="gpt-4o", seed=42)
    output_dict = agent.process_query(query=query)

    # -------------------------------------------------------------
    # Combine the verbose candidate (response_0) with the shorter
    # summary (response) so the frontend and DB both store/show the
    # full answer in one field.
    # -------------------------------------------------------------
    combined_response = (
        (output_dict.get("response_0") or "") +
        (output_dict.get("response") or "")
    )
    output_dict["response"] = combined_response

    logger.info("Agent output (combined): %s", output_dict)

    # Ensure session_id is a valid UUID; if missing or invalid, generate a new one
    raw_session_id = input_dict.get("session_id")
    try:
        session_uuid = uuid.UUID(str(raw_session_id)) if raw_session_id else uuid.uuid4()
    except (ValueError, TypeError):
        session_uuid = uuid.uuid4()

    # -------------------------------------------------------------------
    # Ensure that the sessions table has a matching row (FK requirement)
    # -------------------------------------------------------------------

    course_code = course
    course_id = get_course_id_by_code(course_code)

    # Derive a human-readable title from the first question if none given
    first_line = processed_conversation_search.split("\n", 1)[0]
    default_title = re.sub(r"^LATEST QUESTION:\s*", "", first_line, flags=re.IGNORECASE)[:80]

    ensure_session(
        session_id=str(session_uuid),
        user_id=input_dict.get("user_id", "default_user"),
        course_id=course_id,
        title=input_dict.get("thread_title", default_title or "Chat session")[:100],
    )

    turn_id = log_turn(
        session_id=str(session_uuid),
        user_id=input_dict.get("user_id", "default_user"),
        question=processed_conversation_search,
        response=combined_response,
        question_image=input_dict.get("question_image"),
        response_image=output_dict.get("response_image"),
    )

    # Expose the newly generated turn_id so the frontend can reference it
    if turn_id:
        output_dict["turn_id"] = str(turn_id)

    output_dict["processed_conversation"] = processed_conversation
    output_dict["processed_conversation_search"] = processed_conversation_search

    prod = input_dict.get("prod") == "true"
    version = os.getenv("EDISON_VERSION")
    experiment_name = input_dict.get("experiment_name", "test")

    if input_dict.get("log_blob") == "true":
        log_path_blob = f"logs/{'production' if prod else 'test'}/{version if prod else experiment_name}.jsonl"
        logger.info("Logging to blob path: %s", log_path_blob)
        log_blob({"inputs": input_dict, "outputs": output_dict}, log_path_blob)

    if input_dict.get("log_local") == "true":
        log_path_local = f"logs/{course}/{'production' if prod else 'test'}/{version if prod else experiment_name}.jsonl"
        logger.info("Logging to local path: %s", log_path_local)
        log_local({"inputs": input_dict, "outputs": output_dict}, log_path_local)

    if input_dict.get("post_comment") == "true":
        logger.info("Posting private Edison comment to Ed")
        reply_to_ed(
            course=course,
            id=input_dict.get("comment_id"),
            text="edison" + output_dict["response"],
            post_answer=False,
            private=True
        )

    return jsonify(output_dict)

# ---------------------------------------------------------------------------
# Sessions API
# ---------------------------------------------------------------------------


@app.route("/sessions", methods=["GET"])
def list_sessions():
    """Return a list of chat sessions for the given user.

    Query parameters:
    - user_id (required)
    - course   (optional course code to filter)
    """

    user_id = request.args.get("user_id")
    if not user_id:
        return jsonify(error="user_id required"), 400

    course_code = request.args.get("course")
    if course_code:
        try:
            load_course_config(course_code)
        except Exception:
            pass

    course_id = get_course_id_by_code(course_code) if course_code else None

    cnxn = get_db_connection()
    if not cnxn:
        return jsonify(error="db connection failed"), 500

    cursor = cnxn.cursor()
    try:
        sql = (
            "SELECT s.session_id, s.course_id, s.title, "
            "MAX(t.created_at) AS updated_at "
            "FROM sessions s "
            "LEFT JOIN turns t ON s.session_id = t.session_id "
            "WHERE s.user_id = ? "
        )
        params = [user_id]
        if course_id:
            sql += "AND s.course_id = ? "
            params.append(course_id)
        sql += "GROUP BY s.session_id, s.course_id, s.title "
        sql += "ORDER BY updated_at DESC"

        cursor.execute(sql, *params)

        sessions = []
        for row in cursor.fetchall():
            clean_title = re.sub(r"^LATEST QUESTION:\s*", "", row.title or "", flags=re.IGNORECASE)

            sessions.append(
                {
                    "id": str(row.session_id),
                    "course_id": str(row.course_id) if row.course_id else None,
                    "title": clean_title or "Chat session",
                    "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                }
            )

        return jsonify(sessions=sessions)
    except Exception as e:
        logger.error(f"Failed to list sessions: {e}")
        return jsonify(error="failed"), 500
    finally:
        cursor.close()
        cnxn.close()


# ---------------------------------------------------------------------------
# Messages API
# ---------------------------------------------------------------------------


@app.route("/messages", methods=["GET"])
def list_messages():
    session_id = request.args.get("session_id")
    if not session_id:
        return jsonify(error="session_id required"), 400

    course_code = request.args.get("course")
    if course_code:
        try:
            load_course_config(course_code)
        except Exception:
            pass

    cnxn = get_db_connection()
    if cnxn is None:
        return jsonify(error="db failed"), 500

    cursor = cnxn.cursor()
    try:
        cursor.execute(
            """
            SELECT turn_id, user_id, question, response, question_image_url, response_image_url, created_at
            FROM turns
            WHERE session_id = ?
            ORDER BY created_at ASC
            """,
            session_id,
        )

        messages = []
        for row in cursor.fetchall():
            user_text = re.sub(r"^LATEST QUESTION:\s*", "", row.question, flags=re.IGNORECASE)
            # Only keep first line to avoid dumping context metadata to frontend
            user_text = user_text.split("\n", 1)[0]

            messages.append(
                {
                    "id": str(row.turn_id),
                    "role": "user",
                    "text": user_text,
                    "ts": row.created_at.isoformat(),
                    "document": row.question_image_url,
                }
            )
            messages.append(
                {
                    "id": str(row.turn_id) + "-a",
                    "role": "assistant",
                    "text": row.response,
                    "ts": row.created_at.isoformat(),
                    "document": row.response_image_url,
                }
            )

        return jsonify(messages=messages)
    except Exception as e:
        logger.error(f"Failed to fetch messages: {e}")
        return jsonify(error="failed"), 500
    finally:
        cursor.close()
        cnxn.close()

@app.route("/public", methods=["POST"])
def public_edison_fc():
    logger.info("Loaded API_KEY: %s", os.getenv("API_KEY"))
    if request.headers.get("Authorization") != os.getenv("API_KEY"):
        logger.warning("Unauthorized access attempt")
        return jsonify(error="Unauthorized"), 401

    input_dict = request.json or {}
    logger.info("Received input: %s", input_dict)

    course = input_dict.get("course")
    if not course:
        logger.error("Bad Request: No course specified")
        return jsonify(error="Bad Request: No course specified"), 400
    logger.info("Course: %s", course)
    load_course_config(course)

    version = os.getenv("EDISON_VERSION")
    question_id = input_dict.get("question_id", "")
    input_dict["text"] = xml_to_markdown(unescape(input_dict.get("text", "")))
    post_answer = "thread" in question_id

    logger.info("Deleting comment with ID: %s", input_dict.get("curr_comment_id"))
    delete_comment(course=course, id=input_dict.get("curr_comment_id"))
    logger.info("Deleting comment with ID: %s", input_dict.get("parent_comment_id"))
    delete_comment(course=course, id=input_dict.get("parent_comment_id"))
    input_dict.pop("curr_comment_id", None)
    input_dict.pop("parent_comment_id", None)

    if input_dict.get("log_blob") == "true":
        log_path_blob = f"logs/production/{version}_final.jsonl"
        logger.info("Logging public response to blob: %s", log_path_blob)
        log_blob(input_dict, log_path_blob)

    logger.info("Posting public Edison %s to Ed", 'answer' if post_answer else 'comment')
    reply_to_ed(
        course=course,
        id=question_id.split("_")[-1],
        text=f"publicedison{'answer' if post_answer else 'comment'}{input_dict['text']}",
        post_answer=post_answer,
        private=False
    )
    return jsonify(message="Success")

# ----------------------------------------
# Documents API
# ----------------------------------------

@app.route("/documents", methods=["GET"])
def list_documents():
    """Return a flat list of available course documents (manual retrieval paths).

    Query parameters:
    - course (required): course code such as 'ds100' or 'cs61a'. This maps to
      a folder docs_manual/<course>/ in the Azure Blob container. The function
      returns all blob paths *relative* to that folder so the frontend can
      display friendly names.
    """

    course_code = request.args.get("course")
    if not course_code:
        return jsonify(error="course required"), 400

    try:
        load_course_config(course_code)
    except Exception:
        # Continue even if env for unknown course – might just not need secrets
        pass

    try:
        from azure.storage.blob import BlobServiceClient  # lazy import
        blob_service_client = BlobServiceClient.from_connection_string(os.getenv('AZURE_STORAGE_CONNECTION_STRING'))
        container_client = blob_service_client.get_container_client(os.getenv('AZURE_BLOB_CONTAINER_NAME'))

        prefix = f"docs_manual/{course_code}/"
        documents = []
        for blob in container_client.list_blobs(name_starts_with=prefix):
            # Strip the first two segments (docs_manual/<course>/)
            parts = blob.name.split('/', 2)
            if len(parts) == 3:
                documents.append(parts[2])

        return jsonify(documents=documents)
    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        return jsonify(error="failed"), 500

if __name__ == "__main__":
    app.run(debug=True)

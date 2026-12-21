from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from app.config import DATABASE_URL


def connect_postgres(database_url: str | None = None):
    database_url = database_url or DATABASE_URL
    if not database_url:
        raise RuntimeError("DATABASE_URL must be configured")
    import psycopg
    from psycopg import sql

    parsed = urlsplit(database_url)
    parameters = parse_qsl(parsed.query, keep_blank_values=True)
    schema = next((value for key, value in parameters if key == "schema"), None)
    conninfo = urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urlencode([(key, value) for key, value in parameters if key != "schema"]),
            parsed.fragment,
        )
    )
    connection = psycopg.connect(conninfo, connect_timeout=5, autocommit=True)
    if schema:
        connection.execute(
            sql.SQL("SET search_path TO {}").format(sql.Identifier(schema))
        )
    return connection

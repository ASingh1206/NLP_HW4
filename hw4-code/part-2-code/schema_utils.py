import sqlite3
from typing import Dict, List, Tuple
import re

DB_PATH = 'data/flight_database.db'

def get_database_schema() -> Dict[str, List[Tuple[str, str]]]:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    schema = {}
    for table in tables:
        cursor.execute(f"PRAGMA table_info({table});")
        columns = cursor.fetchall()
        schema[table] = [(col[1], col[2]) for col in columns]
    conn.close()
    return schema

def format_schema_compact() -> str:
    schema = get_database_schema()
    key_tables = ['flight', 'city', 'airport', 'airport_service', 'airline', 'aircraft']
    parts = []
    for table in key_tables:
        if table in schema:
            cols = schema[table][:6]
            names = [c[0] for c in cols]
            parts.append(f"{table}({', '.join(names)})")
    return "Schema: " + " | ".join(parts)

def format_enhanced_input(natural_language: str) -> str:
    schema_info = format_schema_compact()
    return f"""translate English to SQL:
{schema_info}
Question: {natural_language.strip()}
Answer:"""

def format_enhanced_target(sql_query: str) -> str:
    return sql_query.strip() + " END"

def fix_sql_syntax_errors(sql: str) -> str:
    # Ensure spaces around logical parentheses
    sql = re.sub(r'\bAND\(', 'AND (', sql)
    sql = re.sub(r'\bOR\(', 'OR (', sql)
    # Ensure spaces around operators
    sql = re.sub(r'(\w)=(\w)', r'\1 = \2', sql)
    sql = re.sub(r'(\w)<(\w)', r'\1 < \2', sql)
    sql = re.sub(r'(\w)>(\w)', r'\1 > \2', sql)
    # Missing operator heuristics for common columns
    sql = re.sub(r'(\w+\.(?:arrival_time|departure_time))\s+(\d+)(?!\d)(?!\s*[=<>])', r'\1 < \2', sql)
    sql = re.sub(r'(\w+\.capacity)\s+(\d+)(?!\d)(?!\s*[=<>])', r'\1 >= \2', sql)
    sql = re.sub(r'(\w+\.\w+)\s+(\d+)(?!\d)(?!\s*[=<>])', r'\1 = \2', sql)
    return sql

def deduplicate_table_aliases(sql: str) -> str:
    m = re.search(r'FROM\s+(.+?)(?:\s+WHERE|$)', sql, re.IGNORECASE | re.DOTALL)
    if not m:
        return sql
    from_clause = m.group(1).strip()
    pairs = re.findall(r'(\w+)\s+(\w+_\d+)', from_clause)
    if not pairs:
        return sql
    seen = set()
    uniq = []
    for table, alias in pairs:
        if alias not in seen:
            uniq.append(f"{table} {alias}")
            seen.add(alias)
    new_from = ", ".join(uniq)
    if "WHERE" in sql.upper():
        replacement = f"FROM {new_from} WHERE"
        sql = re.sub(r'FROM\s+.+?\s+WHERE', replacement, sql, flags=re.IGNORECASE | re.DOTALL)
    else:
        replacement = f"FROM {new_from}"
        sql = re.sub(r'FROM\s+.+?$', replacement, sql, flags=re.IGNORECASE | re.DOTALL)
    return sql

def extract_sql_from_output(generated_output: str) -> str:
    output = generated_output.strip()
    if " END" in output:
        sql = output.split(" END")[0].strip()
    else:
        sql = output
    sql = fix_sql_syntax_errors(sql)
    sql = deduplicate_table_aliases(sql)
    return sql



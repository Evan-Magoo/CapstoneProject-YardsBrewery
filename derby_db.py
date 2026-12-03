
import os
import jaydebeapi

# Apache Derby installation folder
DERBY_HOME = r"C:\Users\andyt\Downloads\db-derby-10.17.1.0-bin\db-derby-10.17.1.0-bin"

# Project database folder
PROJECT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(
    PROJECT_DIRECTORY, "database", "CanInspectionDB"
)

# Derby Java libraries
JARS = [
    os.path.join(DERBY_HOME, "lib", "derby.jar"),
    os.path.join(DERBY_HOME, "lib", "derbyshared.jar"),
    os.path.join(DERBY_HOME, "lib", "derbytools.jar")
]


def connect_database():
    os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)

    connection = jaydebeapi.connect(
        "org.apache.derby.jdbc.EmbeddedDriver",
        f"jdbc:derby:{DATABASE_PATH};create=true",
        jars=JARS
    )

    return connection


def initialize_tables():
    connection = connect_database()
    cursor = connection.cursor()

    try:
        # Create inspection sessions table
        cursor.execute("""
            CREATE TABLE INSPECTION_SESSIONS (
                SESSION_ID VARCHAR(64) PRIMARY KEY,
                START_TIME VARCHAR(40) NOT NULL,
                END_TIME VARCHAR(40),
                TOTAL_CANS INTEGER DEFAULT 0,
                PASSED_CANS INTEGER DEFAULT 0,
                FAILED_CANS INTEGER DEFAULT 0
            )
        """)

        print("INSPECTION_SESSIONS table created.")

        # Create defective cans table
        cursor.execute("""
            CREATE TABLE DEFECTIVE_CANS (
                CAN_ID INTEGER NOT NULL
                    GENERATED ALWAYS AS IDENTITY,
                SESSION_ID VARCHAR(64) NOT NULL,
                CAN_NUMBER INTEGER NOT NULL,
                INSPECTION_TIME VARCHAR(40) NOT NULL,
                DEFECT_TYPE VARCHAR(100) NOT NULL,
                CONFIDENCE DOUBLE,
                IMAGE_PATH VARCHAR(500) NOT NULL,
                IMAGE_SIZE BIGINT,
                PRIMARY KEY (CAN_ID),
                UNIQUE (SESSION_ID, CAN_NUMBER),
                FOREIGN KEY (SESSION_ID)
                    REFERENCES INSPECTION_SESSIONS(SESSION_ID)
            )
        """)

        print("DEFECTIVE_CANS table created.")

        connection.commit()

    finally:
        cursor.close()
        connection.close()


if __name__ == "__main__":
    try:
        initialize_tables()
        print("Database tables initialized successfully!")

    except Exception as error:
        print("Database setup failed:")
        print(error)

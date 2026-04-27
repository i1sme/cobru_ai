       IDENTIFICATION DIVISION.
       PROGRAM-ID. PREPROCESSOR.

      *  Reads XOR raw text data, normalises to [0,1],
      *  writes processed_data.bin in the all-f64 format
      *  expected by Rust io.rs:
      *    Header:   f64: n_inputs   f64: n_outputs
      *    Per row:  f64 * n_in      f64 * n_out
      *  All values are IEEE 754 double (8 bytes, native LE on macOS).
      *
      *  Input file format (raw/xor.txt):
      *    One record per line: "X1 X2 Y" (space separated, values 0 or 1)

       ENVIRONMENT DIVISION.
       INPUT-OUTPUT SECTION.
       FILE-CONTROL.
           SELECT RAW-FILE  ASSIGN TO "../data/raw/xor.txt"
               ORGANIZATION IS LINE SEQUENTIAL.
           SELECT BIN-FILE  ASSIGN TO "../data/processed_data.bin"
               ORGANIZATION IS SEQUENTIAL
               ACCESS MODE  IS SEQUENTIAL.

       DATA DIVISION.
       FILE SECTION.

       FD RAW-FILE.
       01 RAW-RECORD        PIC X(20).

       FD BIN-FILE.
       01 BIN-RECORD        PIC X(8).

       WORKING-STORAGE SECTION.

       01 WS-EOF            PIC X VALUE 'N'.
           88 EOF           VALUE 'Y'.

       01 WS-RAW            PIC X(20).

       01 WS-X1-NUM         PIC 9 VALUE 0.
       01 WS-X2-NUM         PIC 9 VALUE 0.
       01 WS-Y-NUM          PIC 9 VALUE 0.

      *  COMP-2 = IEEE 754 double (8 bytes); REDEFINES gives raw bytes.
       01 WS-F64            COMP-2.
       01 WS-F64-X          REDEFINES WS-F64 PIC X(8).

      *  File header: 4B "CRAI" magic + 4B u32 version (native LE).
      *  Layout occupies exactly one 8-byte record.
       01 WS-FILE-HDR.
           05 WS-MAGIC      PIC X(4).
           05 WS-VERSION    PIC 9(9) COMP-5.

       01 WS-RECORD-COUNT   PIC 9(5) VALUE 0.

       PROCEDURE DIVISION.

       MAIN-PARA.
           OPEN INPUT  RAW-FILE
           OPEN OUTPUT BIN-FILE

      *    File header: "CRAI" + version=1 (8 bytes total, one record).
           MOVE "CRAI" TO WS-MAGIC
           MOVE 1      TO WS-VERSION
           MOVE WS-FILE-HDR TO BIN-RECORD
           WRITE BIN-RECORD

      *    Shape header: n_inputs=2 (f64), n_outputs=1 (f64)
           MOVE 2.0 TO WS-F64
           MOVE WS-F64-X TO BIN-RECORD
           WRITE BIN-RECORD

           MOVE 1.0 TO WS-F64
           MOVE WS-F64-X TO BIN-RECORD
           WRITE BIN-RECORD

      *    Process each line
           PERFORM UNTIL EOF
               READ RAW-FILE INTO WS-RAW
                   AT END MOVE 'Y' TO WS-EOF
                   NOT AT END
                       PERFORM PROCESS-RECORD
               END-READ
           END-PERFORM

           CLOSE RAW-FILE
           CLOSE BIN-FILE

           DISPLAY "Preprocessed " WS-RECORD-COUNT " records."
           STOP RUN.

       PROCESS-RECORD.
      *    Parse "X1 X2 Y" — values at positions 1,3,5 (single chars).
           MOVE FUNCTION TRIM(WS-RAW) TO WS-RAW
           MOVE FUNCTION NUMVAL(WS-RAW(1:1)) TO WS-X1-NUM
           MOVE FUNCTION NUMVAL(WS-RAW(3:1)) TO WS-X2-NUM
           MOVE FUNCTION NUMVAL(WS-RAW(5:1)) TO WS-Y-NUM

      *    Write X1, X2, Y as three f64 records.
           MOVE WS-X1-NUM TO WS-F64
           MOVE WS-F64-X  TO BIN-RECORD
           WRITE BIN-RECORD

           MOVE WS-X2-NUM TO WS-F64
           MOVE WS-F64-X  TO BIN-RECORD
           WRITE BIN-RECORD

           MOVE WS-Y-NUM  TO WS-F64
           MOVE WS-F64-X  TO BIN-RECORD
           WRITE BIN-RECORD

           ADD 1 TO WS-RECORD-COUNT.

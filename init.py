import os
import time
import datetime
import logging
import sqlite3


class InitProgram:
    def __init__(self):
        # Get current working directory
        self.current_path = os.getcwd() 
        self.pipe_type = os.path.sep 
        self.now = datetime.datetime.now().strftime("%Y%m%d")
    
    def create_dir(self,folder_path):
        # Create folder
        if not os.path.exists(folder_path):
            try:
                os.makedirs(folder_path)                
            except OSError as error:
                print(f"Error creating folder: {error}") 
                
    def crt_luigi_cfg(self,config_pth):
        self.cfg_file_name = f"{config_pth}{self.pipe_type}luigi.cfg"
        
        if not os.path.exists(self.cfg_file_name):            
            with open(self.cfg_file_name,'w') as file:
                file.write("[core]\n")
                file.write('log_level=INFO')
            
                
    def init(self): 
        # Start by creating config file for luigi
        config_pth = f"{self.current_path}{self.pipe_type}config"
        
        # Other required folder
        self.log_path = f"{self.current_path}{self.pipe_type}temp_log"
        self.output_pth = f"{self.current_path}{self.pipe_type}output"
        self.source_pth = f"{self.current_path}{self.pipe_type}landing"
        self.destination_pth = f"{self.current_path}{self.pipe_type}transform"
        self.complete_pth = f"{self.current_path}{self.pipe_type}complete"        
        self.current_date_log = f"{self.log_path}{self.pipe_type}{self.now}" 
        self.current_complete = f"{self.complete_pth}{self.pipe_type}{self.now}" 
        self.database_pth = f"{self.current_path}{self.pipe_type}database"
        
        
        # logging.info("Start Creating folder ...")
        # Check folder what are required to create
        shld_hv = ['database', 'output', 'temp_log', 'config', 'complete','transform', 'landing']
        avail_list = [f for f in os.listdir(self.current_path) if os.path.isdir(f)]
        miss_list = [item for item in shld_hv if item not in avail_list]
        
        if len(miss_list)>0:
            for i in miss_list:
                self.create_dir(os.path.join(self.current_path,i))       
       
        self.crt_luigi_cfg(config_pth)
        self.create_dir(self.current_date_log)
        self.create_dir(self.current_complete)
        
        
    def db_init(self):       
        setup_db = DatabaseFunction()            
        if os.path.exists(self.database_pth):
            db_loc = f"{self.database_pth}{self.pipe_type}data.db"
            if not os.path.exists(db_loc):
                logging.info("Ceating database.")
                with open(db_loc,'w'):
                    pass
                logging.info("Database created.")
                conn=setup_db.crt_conn(db_loc)
                setup_db.crt_all_tbl(conn)
                logging.info("All table created.")
                setup_db.init_insrt_rec(conn)
                logging.info("All initial recored inserted.")
                conn.close()

class DatabaseFunction:
    def __init__(self):
        pass           
    
    def crt_tbl(self,conn,crt_tbl_statement):
        try:
            c = conn.cursor()
            c.execute(crt_tbl_statement)
        except sqlite3.Error as e:
            logging.error(f"Error creating table: {e}")
    def crt_all_tbl(self,conn):
        
        sql_statements = [
            """create table Anomaly(
                Anomaly_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                Anomaly_Name TEXT NOT NULL,
                isNotify INTEGER NOT NULL
            );""",
            """create table AnomalyFeature(
                AnomalyFeature_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                Anomaly_ID INTEGER NOT NULL,
                AnomalyFeature_Name TEXT NOT NULL,
                Status INTEGER NOT NULL,
                DateTime INTEGER,

                FOREIGN KEY (Anomaly_ID) REFERENCES anomaly (Anomaly_ID)
            );""",
            """create table Alert_History(
                Alert_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                AnomalyFeature_ID INTEGER NOT NULL,
                Status INTEGER NOT NULL,
                DateTime_firstCounter INTEGER NOT NULL,
                DateTime_statusInverted INTEGER NOT NULL,
                FOREIGN KEY (AnomalyFeature_ID) REFERENCES Anomaly_feature (AnomalyFeature_ID)
            );""",
            """create table Version(
                Version_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                Anomaly_ID INTEGER NOT NULL,
                Type TEXT NOT NULL,
                Version_code INTEGER NOT NULL,
                DateTime_Start INTEGER NOT NULL,
                DateTime_End INTEGER NOT NULL,

                FOREIGN KEY (Anomaly_ID) REFERENCES anomaly (Anomaly_ID)
            );""",
            """create table Inferencing_1_front_jpg(
                Anomaly_ID INTEGER NOT NULL,
                Version_ID INTEGER NOT NULL,
                Filename TEXT NOT NULL,
                DateTime INTEGER NOT NULL,
                Description TEXT NOT NULL,

                PRIMARY KEY(Filename,DateTime),
                FOREIGN KEY (Anomaly_ID) REFERENCES anomaly (Anomaly_ID),
                FOREIGN KEY (Version_ID) REFERENCES version (Version_ID)
                
            );""",
            """create table Inferencing_1_rear_jpg(
                Anomaly_ID INTEGER NOT NULL,
                Version_ID INTEGER NOT NULL,
                Filename TEXT NOT NULL,
                DateTime INTEGER NOT NULL,
                Description TEXT NOT NULL,

                PRIMARY KEY(Filename,DateTime),
                FOREIGN KEY (Anomaly_ID) REFERENCES anomaly (Anomaly_ID),
                FOREIGN KEY (Version_ID) REFERENCES version (Version_ID)
                
            );""",
            """create table Inferencing_History(
                Anomaly_ID INTEGER NOT NULL,
                Version_ID INTEGER NOT NULL,
                Filename TEXT NOT NULL,
                DateTime INTEGER NOT NULL,
                Description TEXT NOT NULL,

                PRIMARY KEY(Filename,DateTime),
                FOREIGN KEY (Anomaly_ID) REFERENCES anomaly (Anomaly_ID),
                FOREIGN KEY (Version_ID) REFERENCES version (Version_ID)
                
            );""",
            """create table AnomalyFeature_History(
                ID INTEGER PRIMARY KEY AUTOINCREMENT,
                AnomalyFeature_ID INTEGER NOT NULL,
                Anomaly_ID INTEGER NOT NULL,
                AnomalyFeature_Name TEXT NOT NULL,
                Status INTEGER NOT NULL,
                DateTime INTEGER NOT NULL,
                Description TEXT NOT NULL,
                FOREIGN KEY (Anomaly_ID) REFERENCES Anomaly_feature (Anomaly_ID),
                FOREIGN KEY (AnomalyFeature_ID) REFERENCES anomaly (AnomalyFeature_ID)
            );""",
            """create table LineProfile_History(
                LP_history_ID INTEGER NOT NULL,
                AnomalyFeature_ID INTEGER NOT NULL,
                yStart INTEGER NOT NULL,
                yEnd INTEGER NOT NULL,
                DateTime INTEGER NOT NULL,
                Score INTEGER NOT NULL,
                FOREIGN KEY (AnomalyFeature_ID) REFERENCES anomaly (AnomalyFeature_ID)
            );""",
            """create table temp_lineprofile_rear(
                ID INTEGER PRIMARY KEY AUTOINCREMENT,   
                yStart INTEGER NOT NULL,
                yEnd INTEGER NOT NULL,   
                Counter INTEGER NOT NULL,
                FirstCounter_DateTime INTEGER NOT NULL    
            );""",
            """create table temp_lineprofile_front(
                ID INTEGER PRIMARY KEY AUTOINCREMENT,   
                yStart INTEGER NOT NULL,
                yEnd INTEGER NOT NULL,   
                Counter INTEGER NOT NULL,
                FirstCounter_DateTime INTEGER NOT NULL
                
            );"""                        
        ]
        
        for stat in sql_statements:
            self.crt_tbl(conn,stat)
        conn.commit()    
        logging.info("All table created succesfully.")
        
    def crt_conn(self,connection):
        try:       
            conn =sqlite3.connect(connection) 
            logging.info("Connect database successfully.")
        except Exception as e:
            logging.error("Cannot connect to database.")
        
        return conn
    
    def insrt_rec(self,conn,rec_statement):
        try:
            c = conn.cursor()
            c.execute(rec_statement)
        except sqlite3.Error as e:
            logging.error(f"Error inserting record to table: {e}")
    
    
        
    def init_insrt_rec(self,conn):
        
        sql_statements = [
            """
            INSERT INTO Anomaly(Anomaly_Name,isNotify)
            VALUES('Line',0),('Stamp',0);
            """,
            """
            INSERT INTO AnomalyFeature(Anomaly_ID,AnomalyFeature_Name,Status,DateTime)
            VALUES(1,'existLine_front',0,NULL),(1,'existLine_rear',0,NULL),
            (2,'stampMissing',0,NULL),(2,'stamp_lw_qlty',0,NULL);
            """
        ]
        
        for stat in sql_statements:
            self.insrt_rec(conn,stat)
        conn.commit()
        logging.info("Initial record insert succesfully")
        
"""Test the real six-class publishing helpers without opening hardware."""
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
from contextlib import closing
import cv2
import numpy as np
import inspections_db as storage

class SixClassPublishingTests(unittest.TestCase):
    def test_writer_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / 'inspections.db'
            with patch.object(storage, 'DB_PATH', db), patch.dict(sys.modules, {'lgpio':MagicMock(), 'hailo_platform':MagicMock()}):
                spec = importlib.util.spec_from_file_location('six_class_test', Path(__file__).resolve().parents[1] / 'can_inspection_on_6_classes.py')
                app = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(app)
                start = datetime.now().astimezone()
                app.run_info['session_start'] = start
                frame = np.zeros((90,90,3),dtype=np.uint8)
                writer = threading.Thread(target=app.db_writer)
                writer.start()
                app.db_queue.put(('heartbeat',(start,'running',None)))
                app.log_can(1,start,'PASS',None,frame,.95,'good_cans',98,12)
                app.log_can(2,start,'FAIL','DAMAGED RIM',frame,.8,'damaged_rim',93,15)
                app.db_queue.put(('session',(start,datetime.now().astimezone(),2,1,1,'Normal Exit (Q)',None)))
                app.db_queue.put(None)
                writer.join(5)
                self.assertFalse(writer.is_alive())
                with closing(storage.connect(db)) as conn:
                    self.assertEqual(conn.execute('SELECT verdict,yolo_class,processing_ms FROM cans ORDER BY id').fetchall(), [('PASS','good_cans',12),('FAIL','damaged_rim',15)])
                    image = conn.execute("SELECT image_path FROM cans WHERE verdict='FAIL'").fetchone()[0]
                    self.assertEqual(conn.execute('SELECT state FROM sessions').fetchone()[0],'stopped')
                self.assertTrue(Path(image).exists())
                self.assertTrue((root/'shared_data'/f'latest-{storage.session_id(start)}-2.jpg').exists())
                app.shared['frame'] = frame
                app.shared['frame_at'] = app.time.monotonic()
                with patch.object(app.stop_event,'wait',side_effect=lambda _: app.stop_event.set()):
                    app.dashboard_preview_worker()
                self.assertTrue((root/'shared_data/preview.jpg').exists())
                app.publish_metrics(2,1,1)
                metrics = json.loads((root/'shared_data/live_metrics.json').read_text())
                self.assertEqual(metrics['pass_rate'],50)
                self.assertEqual(metrics['station_state'],'stopped')

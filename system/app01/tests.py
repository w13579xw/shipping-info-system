from django.test import TestCase

from django.test import override_settings
from django.core.files.uploadedfile import SimpleUploadedFile
from app01.models import UserInfo, Post, Comment
from app01.views.ship import validate_ship_image
from PIL import Image
from io import BytesIO


@override_settings(ALLOWED_HOSTS=['testserver'])
class ForumWorkflowTests(TestCase):
    """验证新增检索和分页不会扩大用户筛选范围。"""
    @classmethod
    def setUpTestData(cls):
        cls.user = UserInfo.objects.create(username='测试用户', password='unused')
        other = UserInfo.objects.create(username='其他用户', password='unused')
        for n in range(11):
            Post.objects.create(title=f'港口学习{n}', content='航运知识交流', author=cls.user)
        cls.other_post = Post.objects.create(title='其他港口', content='船舶识别', author=other)
        Comment.objects.create(post=cls.other_post, author=cls.user, content='学习评论')
        Comment.objects.create(post=cls.other_post, author=other, content='其他参与者评论')

    def login_session(self):
        session = self.client.session
        session['user_info'] = {'id': self.user.id, 'username': self.user.username}
        session.save()

    def test_keyword_matches_body(self):
        r = self.client.get('/forum/list', {'keyword': '船舶识别'})
        self.assertEqual(r.context['page_obj'].paginator.count, 1)

    def test_empty_result(self):
        r = self.client.get('/forum/list', {'keyword': '不存在的关键词'})
        self.assertContains(r, '未找到匹配帖子')

    def test_second_page_keeps_keyword(self):
        r = self.client.get('/forum/list', {'keyword': '港口', 'page': 2})
        self.assertEqual(len(r.context['posts']), 4)
        self.assertIn('keyword=', r.context['query_string'])

    def test_bad_page_is_recoverable(self):
        r = self.client.get('/forum/list', {'page': 'bad'})
        self.assertEqual(r.context['page_obj'].number, 1)

    def test_my_posts_with_search(self):
        self.login_session()
        r = self.client.get('/forum/list', {'filter': 'my_posts', 'keyword': '港口'})
        self.assertEqual(r.context['page_obj'].paginator.count, 11)

    def test_my_comments(self):
        self.login_session()
        r = self.client.get('/forum/list', {'filter': 'my_comments'})
        self.assertEqual(r.context['page_obj'].paginator.count, 1)
        self.assertEqual(r.context['posts'][0].comment_count, 2)

    def test_invalid_post_does_not_create_record(self):
        self.login_session()
        before = Post.objects.count()
        r = self.client.post('/forum/post/add', {'title': ' ', 'content': '内容'})
        self.assertEqual(Post.objects.count(), before)
        self.assertContains(r, '标题需为1至100字')


class ShipUploadTests(TestCase):
    @override_settings(ALLOWED_HOSTS=['testserver'])
    def test_result_survives_input_cleanup(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch, Mock
        data = BytesIO()
        Image.new('RGB', (32, 32)).save(data, format='PNG')
        prediction = Mock(boxes=[])
        prediction.save.side_effect = lambda filename: Path(filename).write_bytes(b'result')
        model = Mock()
        def predict(source, save):
            self.assertTrue(source.endswith('_input.jpg'))
            self.assertTrue(Path(source).is_file())
            return [prediction]
        model.predict.side_effect = predict
        with TemporaryDirectory() as folder, override_settings(MEDIA_ROOT=folder):
            with patch('app01.views.ship.get_ship_model', return_value=model):
                r = self.client.post('/ship/detect', {'image': SimpleUploadedFile('photo.png', data.getvalue())})
            self.assertEqual(r.status_code, 200)
            files = list((Path(folder)/'ship_detection').iterdir())
            self.assertEqual(len(files), 1)
            self.assertTrue(files[0].name.endswith('_result.jpg'))

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            validate_ship_image(SimpleUploadedFile('fake.jpg', b'not-image'))

    def test_valid_png_is_rewound(self):
        data = BytesIO()
        Image.new('RGB', (32, 32)).save(data, format='PNG')
        upload = SimpleUploadedFile('photo.png', data.getvalue())
        validate_ship_image(upload)
        self.assertEqual(upload.tell(), 0)

    def test_gif_rejected(self):
        data = BytesIO()
        Image.new('RGB', (10, 10)).save(data, format='GIF')
        with self.assertRaises(ValueError):
            validate_ship_image(SimpleUploadedFile('photo.gif', data.getvalue()))

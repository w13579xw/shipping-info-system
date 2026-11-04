from django.shortcuts import render, redirect
from django.contrib import messages
from django.http import JsonResponse
from app01.models import Post, Comment
from django.core.paginator import Paginator
from django.db.models import Q

def forum_list(request):
    """论坛帖子列表"""
    # 记录模块访问
    from app01.models import ModuleVisit, UserInfo
    from django.db.models import Count
    user = None
    if request.session.get('user_info'):
        user = UserInfo.objects.get(id=request.session['user_info']['id'])
    ModuleVisit.objects.create(module_name='forum', user=user)

    filter_type = request.GET.get('filter', 'all')
    sort_by = request.GET.get('sort', 'latest')
    user_id = request.session.get('user_info', {}).get('id')

    # 基础查询集
    if filter_type == 'my_posts' and user_id:
        posts = Post.objects.filter(author_id=user_id)
    elif filter_type == 'my_comments' and user_id:
        posts = Post.objects.filter(id__in=Comment.objects.filter(author_id=user_id).values('post_id'))
    else:
        posts = Post.objects.all()

    # 搜索仅作用于当前用户选择的帖子范围，避免覆盖“我的帖子”筛选。
    keyword = request.GET.get('keyword', '').strip()[:100]
    if keyword:
        posts = posts.filter(Q(title__icontains=keyword) | Q(content__icontains=keyword))
    # 添加评论数注释
    posts = posts.annotate(comment_count=Count('comments'))

    # 排序处理
    if sort_by == 'most_comments':
        posts = posts.order_by('-comment_count', '-created_at')
    else:  # 默认按最新发布时间排序
        posts = posts.order_by('-created_at')

    # 预加载评论
    posts = posts.select_related('author').prefetch_related('comments')
    # 主键用于同一发布时间下的稳定排序，避免相邻分页重复展示。
    posts = posts.order_by(*posts.query.order_by, '-id')
    page = Paginator(posts, 8).get_page(request.GET.get('page', 1))
    query = request.GET.copy()
    query.pop('page', None)

    context = {
        'posts': page,
        'page_obj': page,
        'query_string': query.urlencode(),
        'keyword': keyword,
        'filter_type': filter_type,
        'sort_by': sort_by
    }
    return render(request, 'forum/forum_list.html', context)

def post_detail(request, post_id):
    """帖子详情"""
    post = Post.objects.get(id=post_id)
    comments = post.comments.all()
    return render(request, 'forum/post_detail.html', {'post': post, 'comments': comments})

def post_add(request):
    """发布帖子"""
    if request.method == 'GET':
        return render(request, 'forum/post_add.html')
    
    if not request.session.get('user_info'):
        messages.error(request, '请先登录')
        return redirect('/user/login')
    
    title = request.POST.get('title')
    content = request.POST.get('content')
    user_id = request.session['user_info']['id']
    # 与模型长度保持一致；空白输入及超长内容不写入数据库。
    title = (title or '').strip()
    content = (content or '').strip()
    if not title or len(title) > 100 or not content or len(content) > 20000:
        messages.error(request, '标题需为1至100字，正文需为1至20000字')
        return render(request, 'forum/post_add.html', {'draft_title': title, 'draft_content': content})

    Post.objects.create(
        title=title,
        content=content,
        author_id=user_id
    )
    return redirect('/forum/list')

def comment_add(request, post_id):
    """添加评论"""
    if not request.session.get('user_info'):
        messages.error(request, '请先登录')
        return redirect('/user/login')
    
    content = request.POST.get('content')
    user_id = request.session['user_info']['id']
    
    Comment.objects.create(
        content=content,
        author_id=user_id,
        post_id=post_id
    )
    return redirect(f'/forum/post/{post_id}')

def post_delete(request, post_id):
    """删除帖子"""
    if not request.session.get('user_info'):
        return JsonResponse({'status': 'error', 'message': '请先登录'})
    
    try:
        post = Post.objects.get(id=post_id)
        if post.author_id != request.session['user_info']['id']:
            return JsonResponse({'status': 'error', 'message': '只能删除自己的帖子'})
        
        post.delete()
        return JsonResponse({'status': 'success', 'message': '删除成功'})
    except Post.DoesNotExist:
        return JsonResponse({'status': 'error', 'message': '帖子不存在'})

from django.views.decorators.csrf import csrf_protect

@csrf_protect
def comment_delete(request, comment_id):
    """删除评论"""
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': '不支持的请求方法'})
    
    if not request.session.get('user_info'):
        return JsonResponse({'status': 'error', 'message': '请先登录'})
    
    try:
        comment = Comment.objects.get(id=comment_id)
        if comment.author_id != request.session['user_info']['id']:
            return JsonResponse({'status': 'error', 'message': '只能删除自己的评论'})
        
        post_id = comment.post_id
        comment.delete()
        return JsonResponse({'status': 'success', 'message': '删除成功', 'post_id': post_id})
    except Comment.DoesNotExist:
        return JsonResponse({'status': 'error', 'message': '评论不存在'})
